import itertools
from collections import defaultdict

import numpy as np
import pandas as pd

from src.data_loader import normalize_team
from src.features import FeatureEngineer

# Official FIFA World Cup 2026 group draw (Dec 2025, Washington DC).
GROUPS_2026 = {
    "A": ["Mexico", "South Africa", "South Korea", "Czechia"],
    "B": ["Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["United States", "Paraguay", "Australia", "Turkey"],
    "E": ["Germany", "Curaçao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}

# Display names aligned with train/test.csv where they differ from draw labels.
TEAM_DISPLAY_ALIASES = {
    "Czechia": "Czech Republic",
}


def display_team(name: str) -> str:
    name = normalize_team(name)
    return TEAM_DISPLAY_ALIASES.get(name, name)


def canonical_team(name: str) -> str:
    return normalize_team(name)


class TournamentSimulator:
    def __init__(
        self,
        predictor,
        results_df: pd.DataFrame,
        elo_df: pd.DataFrame,
        team_stats_df: pd.DataFrame,
        rng: np.random.Generator | None = None,
    ):
        self.predictor = predictor
        self.results_df = results_df
        self.elo_df = elo_df
        self.team_stats_df = team_stats_df
        self.feature_engineer = FeatureEngineer()
        self.rng = rng or np.random.default_rng(42)
        self.groups = {
            g: [canonical_team(t) for t in teams] for g, teams in GROUPS_2026.items()
        }
        self.all_teams = sorted({t for teams in self.groups.values() for t in teams})
        self._precompute_caches()

    def _precompute_caches(self) -> None:
        ref_date = pd.Timestamp("2026-06-01")
        elo_sorted = self.elo_df.sort_values(["team", "snapshot_date"])
        mean_elo = float(self.elo_df["elo_rating"].mean())

        self.team_elo: dict[str, float] = {}
        for team in self.all_teams:
            rows = elo_sorted[
                (elo_sorted["team"] == team) & (elo_sorted["snapshot_date"] <= ref_date)
            ]
            self.team_elo[team] = (
                float(rows.iloc[-1]["elo_rating"]) if not rows.empty else mean_elo
            )

        prior = self.results_df[self.results_df["date"] < ref_date].sort_values("date")
        wc_teams = set(self.all_teams)
        history: dict[str, list[dict]] = defaultdict(list)
        h2h_wins: dict[tuple[str, str], int] = defaultdict(int)
        h2h_totals: dict[tuple[str, str], int] = defaultdict(int)

        for _, m in prior.iterrows():
            ht, at = m["home_team"], m["away_team"]
            if ht in wc_teams:
                history[ht].append(
                    {
                        "win": m["home_score"] > m["away_score"],
                        "gf": m["home_score"],
                        "ga": m["away_score"],
                    }
                )
            if at in wc_teams:
                history[at].append(
                    {
                        "win": m["away_score"] > m["home_score"],
                        "gf": m["away_score"],
                        "ga": m["home_score"],
                    }
                )

            if ht in wc_teams and at in wc_teams:
                h2h_totals[(ht, at)] += 1
                h2h_totals[(at, ht)] += 1
                if m["home_score"] > m["away_score"]:
                    h2h_wins[(ht, at)] += 1
                elif m["away_score"] > m["home_score"]:
                    h2h_wins[(at, ht)] += 1

        self.team_form: dict[str, tuple[float, float, float]] = {}
        for team in self.all_teams:
            recent = history.get(team, [])[-5:]
            if not recent:
                self.team_form[team] = (0.5, 1.0, 1.0)
            else:
                self.team_form[team] = (
                    float(np.mean([x["win"] for x in recent])),
                    float(np.mean([x["gf"] for x in recent])),
                    float(np.mean([x["ga"] for x in recent])),
                )

        self.h2h_rate: dict[tuple[str, str], float] = {}
        for home in self.all_teams:
            for away in self.all_teams:
                if home == away:
                    continue
                total = h2h_totals[(home, away)]
                self.h2h_rate[(home, away)] = (
                    h2h_wins[(home, away)] / total if total else 0.5
                )

        latest = (
            self.feature_engineer._latest_team_stats(self.team_stats_df)
            .set_index("team")
        )
        self.team_wc: dict[str, dict[str, float]] = {}
        defaults = {
            "market_value": float(latest["squad_total_market_value_eur"].median()),
            "fifa_rank": float(latest["fifa_rank_pre_tournament"].median()),
            "wc_titles": 0.0,
            "wc_appearances": float(latest["world_cup_participations_before"].median()),
            "avg_age": float(latest["squad_avg_age"].median()),
            "goals_4y": float(latest["goals_scored_last_4y"].median()),
            "wins_4y": float(latest["wins_last_4y"].median()),
        }
        col_map = {
            "market_value": "squad_total_market_value_eur",
            "fifa_rank": "fifa_rank_pre_tournament",
            "wc_titles": "world_cup_titles_before",
            "wc_appearances": "world_cup_participations_before",
            "avg_age": "squad_avg_age",
            "goals_4y": "goals_scored_last_4y",
            "wins_4y": "wins_last_4y",
        }
        for team in self.all_teams:
            row = {}
            for key, col in col_map.items():
                if team in latest.index and pd.notna(latest.at[team, col]):
                    row[key] = float(latest.at[team, col])
                else:
                    row[key] = defaults[key]
            self.team_wc[team] = row

        self.pair_probs: dict[tuple[str, str], dict[str, float]] = {}
        for home in self.all_teams:
            for away in self.all_teams:
                if home == away:
                    continue
                features = self._build_features_from_cache(home, away, neutral=True)
                self.pair_probs[(home, away)] = self.predictor.predict_match_fast(
                    features
                )

    def _build_features_from_cache(
        self, home: str, away: str, neutral: bool = True
    ) -> dict:
        home = canonical_team(home)
        away = canonical_team(away)
        is_neutral = int(neutral)
        home_elo = self.team_elo.get(home, 2000.0)
        away_elo = self.team_elo.get(away, 2000.0)
        elo_diff = home_elo - away_elo
        home_form, home_gf, home_ga = self.team_form.get(home, (0.5, 1.0, 1.0))
        away_form, away_gf, away_ga = self.team_form.get(away, (0.5, 1.0, 1.0))
        home_wc = self.team_wc.get(home, self.team_wc[self.all_teams[0]])
        away_wc = self.team_wc.get(away, self.team_wc[self.all_teams[0]])

        return {
            "elo_diff": elo_diff,
            "home_elo_advantage": elo_diff * (1 - is_neutral),
            "is_neutral": is_neutral,
            "home_form": home_form,
            "away_form": away_form,
            "home_goals_avg": home_gf,
            "away_goals_avg": away_gf,
            "home_conceded_avg": home_ga,
            "away_conceded_avg": away_ga,
            "h2h_home_winrate": self.h2h_rate.get((home, away), 0.5),
            "tournament_weight": 3,
            "home_market_value": home_wc["market_value"],
            "away_market_value": away_wc["market_value"],
            "home_fifa_rank": home_wc["fifa_rank"],
            "away_fifa_rank": away_wc["fifa_rank"],
            "home_wc_titles": home_wc["wc_titles"],
            "away_wc_titles": away_wc["wc_titles"],
            "home_wc_appearances": home_wc["wc_appearances"],
            "away_wc_appearances": away_wc["wc_appearances"],
            "home_avg_age": home_wc["avg_age"],
            "away_avg_age": away_wc["avg_age"],
            "home_goals_4y": home_wc["goals_4y"],
            "away_goals_4y": away_wc["goals_4y"],
            "home_wins_4y": home_wc["wins_4y"],
            "away_wins_4y": away_wc["wins_4y"],
            "home_elo": home_elo,
            "away_elo": away_elo,
        }

    def _build_features(self, home: str, away: str, neutral: bool = True) -> dict:
        return self._build_features_from_cache(home, away, neutral)

    def _simulate_score(self, home_goals_exp: float, away_goals_exp: float) -> tuple[int, int]:
        home = max(0, int(self.rng.poisson(max(home_goals_exp, 0.3))))
        away = max(0, int(self.rng.poisson(max(away_goals_exp, 0.3))))
        return home, away

    def simulate_match(
        self, team1: str, team2: str, knockout: bool = False
    ):
        team1 = canonical_team(team1)
        team2 = canonical_team(team2)
        features = self._build_features_from_cache(team1, team2, neutral=True)
        probs = self.pair_probs.get(
            (team1, team2),
            self.predictor.predict_match_fast(features),
        )

        if knockout:
            home_win = probs["home_win"] + probs["draw"] / 2
            away_win = probs["away_win"] + probs["draw"] / 2
            winner = team1 if self.rng.random() < home_win / (home_win + away_win) else team2
            hg = int(self.rng.poisson(max(features["home_goals_avg"], 0.5)))
            ag = int(self.rng.poisson(max(features["away_goals_avg"], 0.5)))
            if winner == team1 and hg <= ag:
                hg = ag + 1
            elif winner == team2 and ag <= hg:
                ag = hg + 1
            return winner

        choices = ["win", "draw", "loss"]
        weights = [probs["home_win"], probs["draw"], probs["away_win"]]
        outcome = self.rng.choice(choices, p=weights)
        hg = int(self.rng.poisson(max(features["home_goals_avg"], 0.5)))
        ag = int(self.rng.poisson(max(features["away_goals_avg"], 0.5)))

        if outcome == "win" and hg <= ag:
            hg = ag + 1
        elif outcome == "loss" and ag <= hg:
            ag = hg + 1
        elif outcome == "draw" and hg != ag:
            hg = ag

        return outcome, (hg, ag)

    def _init_group_table(self, group_name: str) -> dict:
        return {
            team: {
                "team": team,
                "group": group_name,
                "P": 0,
                "W": 0,
                "D": 0,
                "L": 0,
                "GF": 0,
                "GA": 0,
                "GD": 0,
                "Pts": 0,
            }
            for team in self.groups[group_name]
        }

    def simulate_group_stage(self) -> dict:
        group_tables = {}
        third_place = []

        for group_name, teams in self.groups.items():
            table = self._init_group_table(group_name)
            for t1, t2 in itertools.combinations(teams, 2):
                _, (hg, ag) = self.simulate_match(t1, t2, knockout=False)
                for team, gf, ga, pts, res in [
                    (t1, hg, ag, 3 if hg > ag else 1 if hg == ag else 0, "W" if hg > ag else "D" if hg == ag else "L"),
                    (t2, ag, hg, 3 if ag > hg else 1 if hg == ag else 0, "W" if ag > hg else "D" if hg == ag else "L"),
                ]:
                    row = table[team]
                    row["P"] += 1
                    row["GF"] += gf
                    row["GA"] += ga
                    row["Pts"] += pts
                    row[res] += 1
                    row["GD"] = row["GF"] - row["GA"]

            ranked = sorted(
                table.values(),
                key=lambda r: (r["Pts"], r["GD"], r["GF"]),
                reverse=True,
            )
            for idx, row in enumerate(ranked, start=1):
                row["Rank"] = idx
                row["qualification"] = (
                    "top2" if idx <= 2 else "third" if idx == 3 else "eliminated"
                )

            group_tables[group_name] = ranked
            third = ranked[2].copy()
            third["group"] = group_name
            third_place.append(third)

        best_third = sorted(
            third_place,
            key=lambda r: (r["Pts"], r["GD"], r["GF"], -r["GA"]),
            reverse=True,
        )[:8]

        for row in best_third:
            row["qualification"] = "best_third"
            for group_row in group_tables[row["group"]]:
                if group_row["team"] == row["team"]:
                    group_row["qualification"] = "best_third"
                    break

        qualified = []
        for group_name, ranked in group_tables.items():
            qualified.extend(ranked[:2])
        qualified.extend(best_third)

        return {
            "groups": group_tables,
            "qualified_32": qualified,
            "best_third": best_third,
        }

    def _seed_qualified(self, qualified_32: list[dict]) -> list[str]:
        winners = sorted(
            [q for q in qualified_32 if q.get("Rank") == 1],
            key=lambda r: (r["Pts"], r["GD"], r["GF"]),
            reverse=True,
        )
        runners = sorted(
            [q for q in qualified_32 if q.get("Rank") == 2],
            key=lambda r: (r["Pts"], r["GD"], r["GF"]),
            reverse=True,
        )
        thirds = sorted(
            [q for q in qualified_32 if q.get("qualification") == "best_third"],
            key=lambda r: (r["Pts"], r["GD"], r["GF"], -r["GA"]),
            reverse=True,
        )
        ordered = winners + runners + thirds
        return [q["team"] for q in ordered]

    def simulate_knockout(self, qualified_32: list[dict]) -> dict:
        teams = self._seed_qualified(qualified_32)
        bracket = {"R32": [], "R16": [], "QF": [], "SF": [], "Final": []}

        round_teams = teams
        round_names = ["R32", "R16", "QF", "SF", "Final"]

        for rnd in round_names:
            next_round = []
            for i in range(0, len(round_teams), 2):
                t1, t2 = round_teams[i], round_teams[i + 1]
                winner = self.simulate_match(t1, t2, knockout=True)
                bracket[rnd].append({"home": t1, "away": t2, "winner": winner})
                next_round.append(winner)
            round_teams = next_round

        champion = round_teams[0]
        finalist = bracket["Final"][0]["home"]
        if finalist == champion:
            finalist = bracket["Final"][0]["away"]

        semi_finalists = []
        for m in bracket["SF"]:
            semi_finalists.extend([m["home"], m["away"]])
        semi_finalists = [t for t in semi_finalists if t != champion and t != finalist][:2]

        quarter_finalists = []
        for m in bracket["QF"]:
            quarter_finalists.extend([m["home"], m["away"]])
        quarter_finalists = [
            t for t in quarter_finalists if t not in {champion, finalist, *semi_finalists}
        ][:4]

        return {
            "bracket": bracket,
            "champion": champion,
            "finalist": finalist,
            "semi_finalists": semi_finalists,
            "quarter_finalists": quarter_finalists,
        }

    def run_monte_carlo(self, n: int = 10000) -> pd.DataFrame:
        all_teams = self.all_teams
        counts = {
            team: {
                "champion": 0,
                "final": 0,
                "semi": 0,
                "qf": 0,
                "exit": 0,
            }
            for team in all_teams
        }

        for _ in range(n):
            group_result = self.simulate_group_stage()
            qualified = {q["team"] for q in group_result["qualified_32"]}
            for team in all_teams:
                if team not in qualified:
                    counts[team]["exit"] += 1

            knockout = self.simulate_knockout(group_result["qualified_32"])
            champion = knockout["champion"]
            finalist = knockout["finalist"]
            semis = set(knockout["semi_finalists"])
            qf = set(knockout["quarter_finalists"])

            counts[champion]["champion"] += 1
            counts[finalist]["final"] += 1
            for t in semis:
                counts[t]["semi"] += 1
            for t in qf:
                counts[t]["qf"] += 1

            advanced = {champion, finalist, *semis, *qf}
            for team in qualified:
                if team not in advanced:
                    counts[team]["exit"] += 1

        rows = []
        for team in all_teams:
            rows.append(
                {
                    "team": display_team(team),
                    "team_key": team,
                    "champion_pct": counts[team]["champion"] / n * 100,
                    "final_pct": counts[team]["final"] / n * 100,
                    "semi_pct": counts[team]["semi"] / n * 100,
                    "qf_pct": counts[team]["qf"] / n * 100,
                    "exit_pct": counts[team]["exit"] / n * 100,
                }
            )

        return pd.DataFrame(rows).sort_values("champion_pct", ascending=False).reset_index(drop=True)
