from __future__ import annotations

from datetime import datetime
import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass

from models import Document, Query, RetrievalResult


STOPWORDS = {
    "a",
    "an",
    "and",
    "for",
    "in",
    "latest",
    "me",
    "news",
    "of",
    "on",
    "the",
    "to",
    "update",
    "updates",
}

PLAYER_QUERY_NOISE = {
    "did",
    "does",
    "had",
    "has",
    "have",
    "how",
    "many",
    "state",
    "what",
}

NFL_TEAM_ALIASES = {
    "eagles": {"eagles", "philadelphia", "philly"},
    "chiefs": {"chiefs", "kansas", "kansas city"},
    "cowboys": {"cowboys", "dallas"},
    "giants": {"giants", "new york"},
    "jets": {"jets", "new york"},
    "packers": {"packers", "green bay"},
    "bears": {"bears", "chicago"},
    "lions": {"lions", "detroit"},
    "vikings": {"vikings", "minnesota"},
    "49ers": {"49ers", "niners", "san francisco"},
    "seahawks": {"seahawks", "seattle"},
    "rams": {"rams", "los angeles"},
    "chargers": {"chargers", "los angeles"},
    "broncos": {"broncos", "denver"},
    "raiders": {"raiders", "las vegas"},
    "patriots": {"patriots", "new england"},
    "bills": {"bills", "buffalo"},
    "dolphins": {"dolphins", "miami"},
    "ravens": {"ravens", "baltimore"},
    "steelers": {"steelers", "pittsburgh"},
    "bengals": {"bengals", "cincinnati"},
    "browns": {"browns", "cleveland"},
    "colts": {"colts", "indianapolis"},
    "texans": {"texans", "houston"},
    "titans": {"titans", "tennessee"},
    "jaguars": {"jaguars", "jacksonville", "jags"},
    "saints": {"saints", "new orleans"},
    "falcons": {"falcons", "atlanta"},
    "panthers": {"panthers", "carolina"},
    "buccaneers": {"buccaneers", "tampa bay", "bucs"},
    "commanders": {"commanders", "washington"},
    "cardinals": {"cardinals", "arizona"},
}

INJURY_TERMS = {
    "injury",
    "injuries",
    "injured",
    "questionable",
    "out",
    "hurt",
    "doubtful",
    "inactive",
    "status",
}


def _http_get_json(url: str, headers: dict[str, str] | None = None) -> dict:
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def _slug_from_query(text: str) -> str:
    normalized = "".join(character.lower() if character.isalnum() else "-" for character in text)
    while "--" in normalized:
        normalized = normalized.replace("--", "-")
    return normalized.strip("-") or "query"


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _expanded_terms(query_text: str) -> set[str]:
    tokens = {token for token in _tokenize(query_text) if token not in STOPWORDS}
    expanded = set(tokens)
    for token in list(tokens):
        aliases = NFL_TEAM_ALIASES.get(token)
        if aliases:
            for alias in aliases:
                expanded.update(_tokenize(alias))
    return expanded


def _score_article(query_text: str, item: dict) -> int:
    headline = item.get("headline", "") or ""
    description = item.get("description", "") or item.get("story", "") or ""
    headline_lower = headline.lower()
    description_lower = description.lower()
    combined = f"{headline_lower} {description_lower}"

    score = 0
    expanded_terms = _expanded_terms(query_text)
    query_tokens = set(_tokenize(query_text))

    for term in expanded_terms:
        if term in headline_lower:
            score += 5
        elif term in description_lower:
            score += 2

    if query_tokens & INJURY_TERMS:
        for term in INJURY_TERMS:
            if term in headline_lower:
                score += 6
            elif term in description_lower:
                score += 3

    if query_text.lower() in combined:
        score += 20

    return score


def _article_key(item: dict) -> str:
    headline = item.get("headline", "") or ""
    links = item.get("links", {})
    web_link = links.get("web", {}) if isinstance(links, dict) else {}
    href = web_link.get("href", "") if isinstance(web_link, dict) else ""
    return f"{headline}|{href}"


def _row_value(row: dict, *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


def _safe_number_text(value: object) -> str:
    if value in (None, ""):
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.1f}"


def _player_search_tokens(search_text: str) -> list[str]:
    noise_terms = STOPWORDS | PLAYER_QUERY_NOISE | INJURY_TERMS
    stat_terms = {
        "attempt",
        "attempts",
        "carry",
        "carries",
        "completion",
        "completions",
        "interception",
        "interceptions",
        "pass",
        "passing",
        "receive",
        "receiving",
        "reception",
        "receptions",
        "rush",
        "rushing",
        "sack",
        "sacks",
        "stat",
        "stats",
        "target",
        "targets",
        "td",
        "tds",
        "touchdown",
        "touchdowns",
        "yard",
        "yards",
    }
    noise_terms = noise_terms | stat_terms
    tokens = [token for token in _tokenize(search_text) if not token.isdigit()]
    return [token for token in tokens if token not in noise_terms]


def _score_name_match(search_text: str, candidate: str) -> int:
    search_tokens = _player_search_tokens(search_text)
    candidate_tokens = _tokenize(candidate)
    search_set = set(search_tokens)
    candidate_set = set(candidate_tokens)
    overlap = len(search_set & candidate_set)

    if not search_tokens:
        return overlap

    score = overlap
    candidate_lower = candidate.lower()
    search_lower = " ".join(search_tokens)

    if candidate_lower == search_lower:
        score += 100
    elif search_lower and search_lower in candidate_lower:
        score += 40

    if len(search_tokens) >= 2 and all(token in candidate_set for token in search_tokens):
        score += 50
    elif len(search_tokens) == 1 and search_tokens[0] in candidate_set:
        score += 10

    return score


def _top_player_matches(players: list[dict], search_text: str, limit: int = 5) -> list[dict]:
    search_tokens = _player_search_tokens(search_text)
    scored_players = []
    for player in players:
        display_name = _row_value(
            player,
            "display_name",
            "full_name",
            "player_name",
            "gsis_name",
            "first_name",
        )
        if not display_name:
            first_name = _row_value(player, "first_name")
            last_name = _row_value(player, "last_name")
            display_name = f"{first_name} {last_name}".strip()
        score = _score_name_match(search_text, display_name)
        if score > 0:
            scored_players.append((score, player))
    scored_players.sort(reverse=True, key=lambda pair: pair[0])
    if not scored_players:
        return []

    if len(search_tokens) >= 2:
        exact_full_name_matches = []
        for _, player in scored_players:
            display_name = _row_value(
                player,
                "display_name",
                "full_name",
                "player_name",
                "gsis_name",
            )
            if not display_name:
                display_name = f"{_row_value(player, 'first_name')} {_row_value(player, 'last_name')}".strip()
            candidate_tokens = set(_tokenize(display_name))
            if all(token in candidate_tokens for token in search_tokens):
                exact_full_name_matches.append(player)
        if exact_full_name_matches:
            return exact_full_name_matches[:limit]

    best_score = scored_players[0][0]
    threshold = max(best_score - 15, 1)
    narrowed = [player for score, player in scored_players if score >= threshold]
    return narrowed[:limit]


def _season_columns(stats_rows: list[dict]) -> list[str]:
    candidate_columns = [
        "passing_yards",
        "passing_tds",
        "interceptions",
        "rushing_yards",
        "rushing_tds",
        "receiving_yards",
        "receiving_tds",
        "receptions",
        "targets",
        "carries",
        "completions",
        "attempts",
        "fantasy_points",
    ]
    available = []
    for column in candidate_columns:
        if any(row.get(column) not in (None, "", 0, 0.0) for row in stats_rows):
            available.append(column)
    return available[:5]


def _target_stat_columns(query_text: str) -> list[str]:
    lowered = query_text.lower()
    mappings = [
        (("rushing", "rush"), ["rushing_yards", "rushing_tds", "carries"]),
        (("receiving", "receive"), ["receiving_yards", "receiving_tds", "receptions", "targets"]),
        (("passing", "pass"), ["passing_yards", "passing_tds", "completions", "attempts", "interceptions"]),
        (("interception", "interceptions"), ["interceptions"]),
        (("touchdown", "touchdowns", "td", "tds"), ["rushing_tds", "receiving_tds", "passing_tds"]),
        (("reception", "receptions"), ["receptions", "targets"]),
        (("target", "targets"), ["targets", "receptions"]),
        (("carry", "carries"), ["carries", "rushing_yards"]),
        (("yard", "yards"), ["rushing_yards", "receiving_yards", "passing_yards"]),
    ]
    for terms, columns in mappings:
        if any(term in lowered for term in terms):
            return columns
    return []


def _sum_stat(rows: list[dict], column: str) -> float:
    total = 0.0
    for row in rows:
        value = row.get(column)
        try:
            total += float(value)
        except (TypeError, ValueError):
            continue
    return total


def _is_total_question(query_text: str) -> bool:
    lowered = query_text.lower()
    return (
        "how many" in lowered
        or "total" in lowered
        or "season" in lowered
    )


def _load_table_rows(table: object) -> list[dict]:
    if hasattr(table, "to_dicts"):
        return list(table.to_dicts())
    if hasattr(table, "to_dict"):
        as_dict = table.to_dict(as_series=False)
        keys = list(as_dict.keys())
        length = len(as_dict[keys[0]]) if keys else 0
        return [{key: as_dict[key][index] for key in keys} for index in range(length)]
    if isinstance(table, list):
        return table
    raise RuntimeError("Unsupported nflverse table object returned by nflreadpy.")


def _extract_years(text: str) -> list[int]:
    years = []
    for token in re.findall(r"\b(19\d{2}|20\d{2})\b", text):
        years.append(int(token))
    return years


def _target_seasons_for_query(query: Query, lookback_seasons: int) -> list[int]:
    original_text = str(query.metadata.get("original_query") or query.text)
    years = _extract_years(original_text)
    if years:
        return sorted(set(years), reverse=True)

    current_year = datetime.now().year
    return [current_year - offset for offset in range(lookback_seasons)]


def _load_requested_player_stats(
    nfl: object,
    requested_seasons: list[int],
    extra_fallbacks: int = 3,
) -> tuple[list[int], list[dict]]:
    tried: set[int] = set()
    candidate_years: list[int] = []

    for season in requested_seasons:
        if season not in tried:
            candidate_years.append(season)
            tried.add(season)

    fallback_start = min(requested_seasons) - 1 if requested_seasons else datetime.now().year - 1
    for offset in range(extra_fallbacks):
        season = fallback_start - offset
        if season >= 1999 and season not in tried:
            candidate_years.append(season)
            tried.add(season)

    loaded_seasons: list[int] = []
    stats_rows: list[dict] = []
    for season in candidate_years:
        try:
            table = nfl.load_player_stats([season])
        except Exception as exc:
            print(f"[nflverse] skipping unavailable season {season}: {exc}")
            continue

        season_rows = _load_table_rows(table)
        if season_rows:
            loaded_seasons.append(season)
            stats_rows.extend(season_rows)
            print(f"[nflverse] loaded season {season} with {len(season_rows)} rows")
        if len(loaded_seasons) == len(requested_seasons):
            break

    if not stats_rows:
        raise RuntimeError("No nflverse player stats seasons were available to load.")

    return loaded_seasons, stats_rows


@dataclass(slots=True)
class NflverseStatsRetriever:
    lookback_seasons: int = 2

    def retrieve(self, query: Query) -> RetrievalResult:
        search = query.metadata.get("player") or query.text
        original_query = str(query.metadata.get("original_query") or query.text)
        try:
            import nflreadpy as nfl
        except ImportError as exc:
            raise RuntimeError(
                "nflreadpy is required for stats retrieval. Install it with `pip install nflreadpy`."
            ) from exc

        players_table = nfl.load_players()
        players = _load_table_rows(players_table)
        requested_seasons = _target_seasons_for_query(query, self.lookback_seasons)
        print(f"[nflverse] requested seasons: {requested_seasons}")
        loaded_seasons, stats_rows = _load_requested_player_stats(nfl, requested_seasons)
        print(f"[nflverse] seasons used: {loaded_seasons}")

        matched_players = _top_player_matches(players, str(search))
        matched_ids = {
            _row_value(player, "gsis_id", "player_id", "player_gsis_id", "id")
            for player in matched_players
        }
        matched_ids.discard("")

        documents: list[Document] = []
        for player in matched_players:
            player_id = _row_value(player, "gsis_id", "player_id", "player_gsis_id", "id")
            display_name = _row_value(
                player,
                "display_name",
                "full_name",
                "player_name",
                "gsis_name",
            )
            if not display_name:
                display_name = f"{_row_value(player, 'first_name')} {_row_value(player, 'last_name')}".strip()
            position = _row_value(player, "position", "position_group") or "Unknown position"
            team = _row_value(player, "team", "recent_team", "current_team") or "Unknown team"

            player_stats = []
            for row in stats_rows:
                row_player_id = _row_value(row, "player_id", "gsis_id", "player_gsis_id")
                row_name = _row_value(row, "player_display_name", "display_name", "player_name")
                if player_id and row_player_id == player_id:
                    player_stats.append(row)
                elif not player_id and row_name and row_name.lower() == display_name.lower():
                    player_stats.append(row)

            player_stats.sort(
                key=lambda row: (
                    _row_value(row, "season") or "0",
                    _row_value(row, "week") or "0",
                ),
                reverse=True,
            )
            requested_years = set(_extract_years(original_query))
            if requested_years:
                season_rows = [
                    row for row in player_stats
                    if _row_value(row, "season") and int(_row_value(row, "season")) in requested_years
                ]
            else:
                season_rows = player_stats

            preferred_columns = _target_stat_columns(original_query)
            recent_rows = season_rows[:3] if season_rows else player_stats[:3]
            stat_columns = preferred_columns or _season_columns(recent_rows)
            stat_parts = []

            content = f"{display_name} is a {position} for {team}."
            if _is_total_question(original_query) and season_rows and stat_columns:
                season_label = ", ".join(sorted({_row_value(row, "season") for row in season_rows if _row_value(row, "season")})) or "requested season"
                totals = []
                for column in stat_columns:
                    total = _sum_stat(season_rows, column)
                    total_text = _safe_number_text(total)
                    if total_text and total_text != "0":
                        totals.append(f"{column}={total_text}")
                if totals:
                    week_count = len([row for row in season_rows if _row_value(row, "week")])
                    content = (
                        f"{content} Season totals for {season_label}: {', '.join(totals)}. "
                        f"Weekly rows included: {week_count}."
                    )
                else:
                    content = f"{content} No matching totals found for the requested season."
            else:
                for row in recent_rows:
                    season = _row_value(row, "season") or "unknown season"
                    week = _row_value(row, "week")
                    label = f"{season}"
                    if week:
                        label = f"{season} week {week}"
                    metrics = []
                    for column in stat_columns:
                        value = _safe_number_text(row.get(column))
                        if value:
                            metrics.append(f"{column}={value}")
                    if metrics:
                        stat_parts.append(f"{label}: {', '.join(metrics)}")
                if stat_parts:
                    content = f"{content} Recent nflverse stats: {'; '.join(stat_parts)}."
            documents.append(
                Document(
                    id=player_id or _slug_from_query(display_name),
                    title=display_name or "Player",
                    content=content,
                    source="nflverse",
                    metadata={"player": player, "stats": recent_rows},
                )
            )

        if not documents and matched_ids:
            for row in stats_rows:
                row_player_id = _row_value(row, "player_id", "gsis_id", "player_gsis_id")
                if row_player_id not in matched_ids:
                    continue
                display_name = _row_value(row, "player_display_name", "display_name", "player_name") or "Player"
                team = _row_value(row, "recent_team", "team", "posteam") or "Unknown team"
                season = _row_value(row, "season") or "unknown season"
                stat_columns = _season_columns([row])
                metrics = []
                for column in stat_columns:
                    value = _safe_number_text(row.get(column))
                    if value:
                        metrics.append(f"{column}={value}")
                content = f"{display_name} stats for {season} with {team}"
                if metrics:
                    content = f"{content}: {', '.join(metrics)}."
                documents.append(
                    Document(
                        id=row_player_id or _slug_from_query(display_name),
                        title=display_name,
                        content=content,
                        source="nflverse",
                        metadata={"stats": row},
                    )
                )
                if len(documents) == 5:
                    break

        return RetrievalResult(
            agent_name="nflverse-stats-agent",
            search_query=str(search),
            documents=documents,
        )


@dataclass(slots=True)
class EspnNewsRetriever:
    sport: str = "football"
    league: str = "nfl"
    page_size: int = 50
    max_pages: int = 10

    def retrieve(self, query: Query) -> RetrievalResult:
        search_query = str(query.metadata.get("original_query") or query.text)
        topic = urllib.parse.quote(query.text)
        all_articles: list[dict] = []
        seen_keys: set[str] = set()

        for page in range(1, self.max_pages + 1):
            url = (
                "https://site.api.espn.com/apis/site/v2/sports/"
                f"{self.sport}/{self.league}/news?limit={self.page_size}&page={page}"
                f"&lang=en&region=us&contentorigin=espn&query={topic}"
            )
            payload = _http_get_json(url)
            page_articles = payload.get("articles", [])
            print(f"[espn] page={page} raw articles retrieved: {len(page_articles)}")

            new_count = 0
            for item in page_articles:
                key = _article_key(item)
                if key not in seen_keys:
                    seen_keys.add(key)
                    all_articles.append(item)
                    new_count += 1

            if not page_articles or len(page_articles) < self.page_size or new_count == 0:
                break

        articles = all_articles
        print(f"[espn] total unique articles retrieved: {len(articles)}")
        scored_articles = []
        for item in articles:
            score = _score_article(search_query, item)
            if score > 0:
                scored_articles.append((score, item))

        scored_articles.sort(reverse=True, key=lambda pair: pair[0])
        articles = [item for _, item in scored_articles[:5]]

        if not articles:
            articles = all_articles[:5]

        documents: list[Document] = []
        for item in articles:
            headline = item.get("headline", "Headline unavailable")
            description = item.get("description") or item.get("story") or "No summary available."
            link = ""
            links = item.get("links", {})
            web_link = links.get("web", {})
            if isinstance(web_link, dict):
                href = web_link.get("href")
                if href:
                    link = f" Link: {href}"
            documents.append(
                Document(
                    id=_slug_from_query(headline),
                    title=headline,
                    content=f"{description}{link}",
                    source="espn-news",
                    metadata=item,
                )
            )

        return RetrievalResult(
            agent_name="espn-news-agent",
            search_query=search_query,
            documents=documents,
        )
