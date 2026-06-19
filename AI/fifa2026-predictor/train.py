from pathlib import Path

from src.data_loader import DataLoader
from src.features import FeatureEngineer
from src.model import Predictor


def main() -> None:
    loader = DataLoader()
    engineer = FeatureEngineer()

    print("Loading data...")
    results = loader.load_results()
    elo = loader.load_elo()
    team_stats = loader.load_team_stats()

    print("Merging Elo ratings...")
    merged = loader.merge_elo_into_results(results, elo)

    print("Engineering features...")
    featured = engineer.build_all(merged, team_stats)
    feature_cols = engineer.get_feature_columns()

    print(f"Training on {len(featured[featured['date'] < '2022-01-01']):,} matches...")
    predictor = Predictor()
    predictor.train(featured, feature_cols)

    importance = predictor.get_feature_importance()
    if not importance.empty:
        print("\nTop 10 feature importances:")
        print(importance.head(10).to_string(index=False, float_format="%.4f"))

    print("\nDone! Run: streamlit run app.py")


if __name__ == "__main__":
    main()
