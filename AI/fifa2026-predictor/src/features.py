import numpy as np
import pandas as pd
from collections import defaultdict

from src.data_loader import normalize_team

FEATURE_COLUMNS = [
    "elo_diff",
    "home_elo_advantage",
    "is_neutral",
    "home_form",
    "away_form",
    "home_goals_avg",
    "away_goals_avg",
    "home_conceded_avg",
    "away_conceded_avg",
    "h2h_home_winrate",
    "tournament_weight",
    "home_market_value",
    "away_market_value",
    "home_fifa_rank",
    "away_fifa_rank",
    "home_wc_titles",
    "away_wc_titles",
    "home_wc_appearances",
    "away_wc_appearances",
    "home_avg_age",
    "away_avg_age",
    "home_goals_4y",
    "away_goals_4y",
    "home_wins_4y",
    "away_wins_4y",
]

MAJOR_TOURNAMENTS = {
    "FIFA World Cup",
    "UEFA Euro",
    "Copa America",
    "Copa América",
    "AFCON",
    "Africa Cup of Nations",
}


class FeatureEngineer:
    def create_target(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["outcome"] = np.select(
            [
                out["home_score"] > out["away_score"],
                out["home_score"] == out["away_score"],
            ],
            [1, 0],
            default=-1,
        )
        return out

    def add_rolling_form(self, df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
        out = df.sort_values("date").reset_index(drop=True).copy()
        records = []

        for _, row in out.iterrows():
            records.append(
                {
                    "home_win": 1 if row["home_score"] > row["away_score"] else 0,
                    "away_win": 1 if row["away_score"] > row["home_score"] else 0,
                    "home_goals": row["home_score"],
                    "away_goals": row["away_score"],
                    "home_conceded": row["away_score"],
                    "away_conceded": row["home_score"],
                    "home_team": row["home_team"],
                    "away_team": row["away_team"],
                    "date": row["date"],
                }
            )

        events = pd.DataFrame(records)
        team_history: dict[str, list[dict]] = {}

        home_form, away_form = [], []
        home_goals_avg, away_goals_avg = [], []
        home_conceded_avg, away_conceded_avg = [], []

        for _, ev in events.iterrows():
            ht, at = ev["home_team"], ev["away_team"]

            def win_rate(team: str) -> float:
                hist = team_history.get(team, [])
                if not hist:
                    return 0.5
                recent = hist[-window:]
                return float(np.mean([m["win"] for m in recent]))

            def avg_metric(team: str, key: str) -> float:
                hist = team_history.get(team, [])
                if not hist:
                    return 1.0
                recent = hist[-window:]
                return float(np.mean([m[key] for m in recent]))

            home_form.append(win_rate(ht))
            away_form.append(win_rate(at))
            home_goals_avg.append(avg_metric(ht, "goals_for"))
            away_goals_avg.append(avg_metric(at, "goals_for"))
            home_conceded_avg.append(avg_metric(ht, "goals_against"))
            away_conceded_avg.append(avg_metric(at, "goals_against"))

            for team, win, gf, ga in [
                (ht, ev["home_win"], ev["home_goals"], ev["home_conceded"]),
                (at, ev["away_win"], ev["away_goals"], ev["away_conceded"]),
            ]:
                team_history.setdefault(team, []).append(
                    {"win": win, "goals_for": gf, "goals_against": ga, "date": ev["date"]}
                )

        out["home_form"] = home_form
        out["away_form"] = away_form
        out["home_goals_avg"] = home_goals_avg
        out["away_goals_avg"] = away_goals_avg
        out["home_conceded_avg"] = home_conceded_avg
        out["away_conceded_avg"] = away_conceded_avg
        return out

    def add_elo_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["elo_diff"] = out["home_elo"] - out["away_elo"]
        if "is_neutral" not in out.columns:
            neutral = out["neutral"]
            if neutral.dtype == object:
                neutral = neutral.astype(str).str.upper().isin(["TRUE", "1", "T"])
            out["is_neutral"] = neutral.astype(int)
        out["home_elo_advantage"] = out["elo_diff"] * (1 - out["is_neutral"])
        return out

    def add_h2h(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.sort_values("date").reset_index(drop=True).copy()
        wins: dict[tuple[str, str], int] = defaultdict(int)
        totals: dict[tuple[str, str], int] = defaultdict(int)
        h2h_rates = []

        for _, row in out.iterrows():
            ht, at = row["home_team"], row["away_team"]
            total = totals[(ht, at)]
            h2h_rates.append(wins[(ht, at)] / total if total else 0.5)

            totals[(ht, at)] += 1
            totals[(at, ht)] += 1
            if row["home_score"] > row["away_score"]:
                wins[(ht, at)] += 1
            elif row["away_score"] > row["home_score"]:
                wins[(at, ht)] += 1

        out["h2h_home_winrate"] = h2h_rates
        return out

    def add_tournament_weight(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        def weight(tournament: str) -> int:
            t = str(tournament)
            if any(name in t for name in MAJOR_TOURNAMENTS):
                return 3
            if "Qualification" in t or "Qualifier" in t:
                return 2
            if "Friendly" in t:
                return 1
            return 1

        out["tournament_weight"] = out["tournament"].map(weight)
        return out

    def _latest_team_stats(self, team_stats_df: pd.DataFrame) -> pd.DataFrame:
        stats = team_stats_df.copy()
        stats["team"] = stats["team"].map(normalize_team)
        return (
            stats.sort_values("version")
            .groupby("team", as_index=False)
            .last()
        )

    def add_team_wc_stats(self, df: pd.DataFrame, team_stats_df: pd.DataFrame) -> pd.DataFrame:
        latest = self._latest_team_stats(team_stats_df)
        rename_map = {
            "squad_total_market_value_eur": "market_value",
            "fifa_rank_pre_tournament": "fifa_rank",
            "world_cup_titles_before": "wc_titles",
            "world_cup_participations_before": "wc_appearances",
            "squad_avg_age": "avg_age",
            "goals_scored_last_4y": "goals_4y",
            "wins_last_4y": "wins_4y",
        }
        slim = latest[["team"] + list(rename_map.keys())].rename(columns=rename_map)

        home = slim.add_prefix("home_").rename(columns={"home_team": "home_team"})
        away = slim.add_prefix("away_").rename(columns={"away_team": "away_team"})

        out = df.merge(home, on="home_team", how="left")
        out = out.merge(away, on="away_team", how="left")
        return out

    def get_feature_columns(self) -> list[str]:
        return FEATURE_COLUMNS.copy()

    def build_all(self, df: pd.DataFrame, team_stats_df: pd.DataFrame) -> pd.DataFrame:
        out = self.create_target(df)
        out = self.add_rolling_form(out)
        out = self.add_elo_features(out)
        out = self.add_h2h(out)
        out = self.add_tournament_weight(out)
        out = self.add_team_wc_stats(out, team_stats_df)

        feature_cols = self.get_feature_columns()
        medians = out[feature_cols].median(numeric_only=True)
        out[feature_cols] = out[feature_cols].fillna(medians)
        return out

    def build_match_features(
        self,
        home_team: str,
        away_team: str,
        neutral: bool,
        results_df: pd.DataFrame,
        elo_df: pd.DataFrame,
        team_stats_df: pd.DataFrame,
        reference_date: pd.Timestamp | None = None,
    ) -> dict:
        home_team = normalize_team(home_team)
        away_team = normalize_team(away_team)
        ref_date = reference_date or pd.Timestamp("2026-06-01")

        elo_sorted = elo_df.sort_values(["team", "snapshot_date"])
        mean_elo = float(elo_df["elo_rating"].mean())

        def team_elo(team: str) -> float:
            rows = elo_sorted[
                (elo_sorted["team"] == team) & (elo_sorted["snapshot_date"] <= ref_date)
            ]
            if rows.empty:
                return mean_elo
            return float(rows.iloc[-1]["elo_rating"])

        home_elo = team_elo(home_team)
        away_elo = team_elo(away_team)
        is_neutral = int(neutral)
        elo_diff = home_elo - away_elo

        prior = results_df[results_df["date"] < ref_date].sort_values("date")

        def team_form(team: str) -> tuple[float, float, float]:
            matches = []
            for _, m in prior.iterrows():
                if m["home_team"] == team:
                    matches.append(
                        {
                            "win": m["home_score"] > m["away_score"],
                            "gf": m["home_score"],
                            "ga": m["away_score"],
                        }
                    )
                elif m["away_team"] == team:
                    matches.append(
                        {
                            "win": m["away_score"] > m["home_score"],
                            "gf": m["away_score"],
                            "ga": m["home_score"],
                        }
                    )
            recent = matches[-5:]
            if not recent:
                return 0.5, 1.0, 1.0
            return (
                float(np.mean([x["win"] for x in recent])),
                float(np.mean([x["gf"] for x in recent])),
                float(np.mean([x["ga"] for x in recent])),
            )

        home_form, home_gf, home_ga = team_form(home_team)
        away_form, away_gf, away_ga = team_form(away_team)

        h2h = prior[
            ((prior["home_team"] == home_team) & (prior["away_team"] == away_team))
            | ((prior["home_team"] == away_team) & (prior["away_team"] == home_team))
        ]
        if h2h.empty:
            h2h_rate = 0.5
        else:
            wins, total = 0, 0
            for _, m in h2h.iterrows():
                total += 1
                if m["home_team"] == home_team:
                    wins += int(m["home_score"] > m["away_score"])
                else:
                    wins += int(m["away_score"] > m["home_score"])
            h2h_rate = wins / total

        latest = self._latest_team_stats(team_stats_df).set_index("team")

        def stat(team: str, col: str, default: float) -> float:
            if team not in latest.index:
                return default
            val = latest.at[team, col]
            return float(val) if pd.notna(val) else default

        defaults = {
            "squad_total_market_value_eur": latest["squad_total_market_value_eur"].median(),
            "fifa_rank_pre_tournament": latest["fifa_rank_pre_tournament"].median(),
            "world_cup_titles_before": 0,
            "world_cup_participations_before": latest["world_cup_participations_before"].median(),
            "squad_avg_age": latest["squad_avg_age"].median(),
            "goals_scored_last_4y": latest["goals_scored_last_4y"].median(),
            "wins_last_4y": latest["wins_last_4y"].median(),
        }

        features = {
            "elo_diff": elo_diff,
            "home_elo_advantage": elo_diff * (1 - is_neutral),
            "is_neutral": is_neutral,
            "home_form": home_form,
            "away_form": away_form,
            "home_goals_avg": home_gf,
            "away_goals_avg": away_gf,
            "home_conceded_avg": home_ga,
            "away_conceded_avg": away_ga,
            "h2h_home_winrate": h2h_rate,
            "tournament_weight": 3,
            "home_market_value": stat(
                home_team, "squad_total_market_value_eur", defaults["squad_total_market_value_eur"]
            ),
            "away_market_value": stat(
                away_team, "squad_total_market_value_eur", defaults["squad_total_market_value_eur"]
            ),
            "home_fifa_rank": stat(
                home_team, "fifa_rank_pre_tournament", defaults["fifa_rank_pre_tournament"]
            ),
            "away_fifa_rank": stat(
                away_team, "fifa_rank_pre_tournament", defaults["fifa_rank_pre_tournament"]
            ),
            "home_wc_titles": stat(home_team, "world_cup_titles_before", 0),
            "away_wc_titles": stat(away_team, "world_cup_titles_before", 0),
            "home_wc_appearances": stat(
                home_team, "world_cup_participations_before", defaults["world_cup_participations_before"]
            ),
            "away_wc_appearances": stat(
                away_team, "world_cup_participations_before", defaults["world_cup_participations_before"]
            ),
            "home_avg_age": stat(home_team, "squad_avg_age", defaults["squad_avg_age"]),
            "away_avg_age": stat(away_team, "squad_avg_age", defaults["squad_avg_age"]),
            "home_goals_4y": stat(home_team, "goals_scored_last_4y", defaults["goals_scored_last_4y"]),
            "away_goals_4y": stat(away_team, "goals_scored_last_4y", defaults["goals_scored_last_4y"]),
            "home_wins_4y": stat(home_team, "wins_last_4y", defaults["wins_last_4y"]),
            "away_wins_4y": stat(away_team, "wins_last_4y", defaults["wins_last_4y"]),
            "home_elo": home_elo,
            "away_elo": away_elo,
        }
        return features
