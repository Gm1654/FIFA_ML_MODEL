from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Normalize team names across datasets (results, elo, train/test).
TEAM_NAME_MAP = {
    "Czech Republic": "Czechia",
    "Czechoslovakia": "Czechia",
    "Türkiye": "Turkey",
    "Turkey": "Turkey",
    "Korea Republic": "South Korea",
    "Republic of Korea": "South Korea",
    "IR Iran": "Iran",
    "Côte d'Ivoire": "Ivory Coast",
    "Cote d'Ivoire": "Ivory Coast",
    "Cabo Verde": "Cape Verde",
    "Cura?o": "Curaçao",
    "Curacao": "Curaçao",
    "USA": "United States",
    "DR Congo": "DR Congo",
    "Congo DR": "DR Congo",
}


def normalize_team(name: str) -> str:
    if pd.isna(name):
        return name
    name = str(name).strip()
    return TEAM_NAME_MAP.get(name, name)


class DataLoader:
    def __init__(self, data_dir: Path | None = None):
        self.data_dir = Path(data_dir) if data_dir else DATA_DIR

    def load_results(self) -> pd.DataFrame:
        path = self.data_dir / "results.csv"
        df = pd.read_csv(path)
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["date"] >= "1990-01-01"].copy()
        df["home_team"] = df["home_team"].map(normalize_team)
        df["away_team"] = df["away_team"].map(normalize_team)
        if df["neutral"].dtype == object:
            df["neutral"] = df["neutral"].astype(str).str.upper().isin(["TRUE", "1", "T"])
        return df.reset_index(drop=True)

    def load_elo(self) -> pd.DataFrame:
        path = self.data_dir / "elo_ratings_wc2026.csv"
        df = pd.read_csv(path)
        df = df.rename(columns={"country": "team", "rating": "elo_rating"})
        df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
        df["team"] = df["team"].map(normalize_team)
        return df[["team", "elo_rating", "snapshot_date"]].copy()

    def load_team_stats(self) -> pd.DataFrame:
        train = pd.read_csv(self.data_dir / "train.csv")
        test = pd.read_csv(self.data_dir / "test.csv", encoding="utf-8", encoding_errors="replace")
        combined = pd.concat([train, test], ignore_index=True)
        combined["team"] = combined["team"].map(normalize_team)
        return combined

    def merge_elo_into_results(
        self, results_df: pd.DataFrame, elo_df: pd.DataFrame
    ) -> pd.DataFrame:
        df = results_df.copy().reset_index(drop=True)
        df["_match_id"] = df.index
        mean_elo = float(elo_df["elo_rating"].mean())

        elo_sorted = (
            elo_df[["team", "snapshot_date", "elo_rating"]]
            .sort_values("snapshot_date")
            .reset_index(drop=True)
        )

        def merge_side(team_col: str, output_col: str) -> pd.DataFrame:
            side = (
                df[["_match_id", "date", team_col]]
                .rename(columns={team_col: "team"})
                .sort_values("date")
                .reset_index(drop=True)
            )
            merged = pd.merge_asof(
                side,
                elo_sorted,
                left_on="date",
                right_on="snapshot_date",
                by="team",
                direction="backward",
            )
            return merged[["_match_id", "elo_rating"]].rename(
                columns={"elo_rating": output_col}
            )

        home = merge_side("home_team", "home_elo")
        away = merge_side("away_team", "away_elo")

        df = df.merge(home, on="_match_id", how="left")
        df = df.merge(away, on="_match_id", how="left")
        df[["home_elo", "away_elo"]] = df[["home_elo", "away_elo"]].fillna(mean_elo)
        return df.drop(columns=["_match_id"])
