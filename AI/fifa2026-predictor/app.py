from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import DATA_DIR, DataLoader, normalize_team
from src.features import FeatureEngineer
from src.model import Predictor
from src.simulator import TournamentSimulator, display_team

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"

st.set_page_config(
    page_title="FIFA World Cup 2026 Predictor",
    page_icon="WC",
    layout="wide",
)


@st.cache_data
def load_results():
    return DataLoader(DATA_DIR).load_results()


@st.cache_data
def load_elo():
    return DataLoader(DATA_DIR).load_elo()


@st.cache_data
def load_team_stats():
    return DataLoader(DATA_DIR).load_team_stats()


@st.cache_data
def load_wc_teams():
    stats = load_team_stats()
    teams_2026 = stats[stats["version"] == 2026].copy()
    teams_2026["team"] = teams_2026["team"].map(normalize_team)
    teams_2026["display_name"] = teams_2026["team"].map(display_team)
    return teams_2026.sort_values("display_name")


@st.cache_resource
def load_predictor():
    if not MODEL_PATH.exists():
        return train_compatible_predictor()
    try:
        return Predictor.load(MODEL_PATH)
    except Exception:
        return train_compatible_predictor()


def train_compatible_predictor():
    loader = DataLoader(DATA_DIR)
    engineer = FeatureEngineer()
    results = loader.load_results()
    elo = loader.load_elo()
    team_stats = loader.load_team_stats()
    merged = loader.merge_elo_into_results(results, elo)
    featured = engineer.build_all(merged, team_stats)
    predictor = Predictor()
    predictor.train(featured, engineer.get_feature_columns())
    return predictor


@st.cache_resource
def load_simulator():
    predictor = load_predictor()
    if predictor is None:
        return None
    loader = DataLoader(DATA_DIR)
    return TournamentSimulator(
        predictor,
        loader.load_results(),
        loader.load_elo(),
        loader.load_team_stats(),
    )


def color_group_rows(row):
    qual = row.get("_qualification", "")
    if qual == "top2":
        return ["background-color: #c8e6c9"] * len(row)
    if qual == "best_third":
        return ["background-color: #fff9c4"] * len(row)
    return [""] * len(row)


def render_match_predictor():
    st.title("Match Predictor")
    predictor = load_predictor()
    if predictor is None:
        st.error("Please run: python train.py first")
        return

    teams_df = load_wc_teams()
    display_names = teams_df["display_name"].tolist()
    name_to_key = dict(zip(teams_df["display_name"], teams_df["team"]))

    col1, col2 = st.columns(2)
    with col1:
        home_display = st.selectbox("Home Team", display_names, index=0)
    with col2:
        away_display = st.selectbox(
            "Away Team", display_names, index=min(1, len(display_names) - 1)
        )

    neutral = st.checkbox("Neutral Venue", value=True)

    if st.button("Predict", type="primary"):
        home = name_to_key[home_display]
        away = name_to_key[away_display]
        if home == away:
            st.warning("Please select two different teams.")
            return

        engineer = FeatureEngineer()
        features = engineer.build_match_features(
            home,
            away,
            neutral=neutral,
            results_df=load_results(),
            elo_df=load_elo(),
            team_stats_df=load_team_stats(),
        )
        probs = predictor.predict_match(features)

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Home Win", f"{probs['home_win'] * 100:.1f}%")
            st.progress(probs["home_win"])
        with m2:
            st.metric("Draw", f"{probs['draw'] * 100:.1f}%")
            st.progress(probs["draw"])
        with m3:
            st.metric("Away Win", f"{probs['away_win'] * 100:.1f}%")
            st.progress(probs["away_win"])

        e1, e2 = st.columns(2)
        with e1:
            st.metric(f"{home_display} Elo", f"{features['home_elo']:.0f}")
        with e2:
            st.metric(f"{away_display} Elo", f"{features['away_elo']:.0f}")

        st.caption("Elo reflects team strength based on all historical results")


def render_tournament_simulator():
    st.title("Tournament Simulator")
    if load_predictor() is None:
        st.error("Please run: python train.py first")
        return

    if st.button("Simulate Tournament", type="primary"):
        sim = load_simulator()
        if sim is None:
            st.error("Please run: python train.py first")
            return

        group_result = sim.simulate_group_stage()
        knockout = sim.simulate_knockout(group_result["qualified_32"])

        st.subheader("Group Stage")
        for group_name in sorted(group_result["groups"].keys()):
            rows = []
            for r in group_result["groups"][group_name]:
                rows.append(
                    {
                        "Rank": r["Rank"],
                        "Team": display_team(r["team"]),
                        "P": r["P"],
                        "W": r["W"],
                        "D": r["D"],
                        "L": r["L"],
                        "GF": r["GF"],
                        "GA": r["GA"],
                        "GD": r["GD"],
                        "Pts": r["Pts"],
                        "_qualification": r.get("qualification", ""),
                    }
                )
            df = pd.DataFrame(rows)
            styled = df.style.apply(color_group_rows, axis=1).hide(
                subset=["_qualification"], axis="columns"
            )
            st.markdown(f"**Group {group_name}**")
            st.dataframe(styled, use_container_width=True, hide_index=True)

        st.subheader("Knockout Bracket")
        for rnd in ["R32", "R16", "QF", "SF", "Final"]:
            st.markdown(f"**{rnd}**")
            for match in knockout["bracket"][rnd]:
                st.write(
                    f"{display_team(match['home'])} vs {display_team(match['away'])} "
                    f"-> **{display_team(match['winner'])}**"
                )

        st.markdown(f"## Champion: {display_team(knockout['champion'])}")
        st.balloons()


def render_championship_odds():
    st.title("Championship Odds")
    if load_predictor() is None:
        st.error("Please run: python train.py first")
        return

    n_sims = 10000
    if st.button(f"Run {n_sims:,} Simulations", type="primary"):
        sim = load_simulator()
        if sim is None:
            st.error("Please run: python train.py first")
            return

        progress = st.progress(0.0)
        status = st.empty()
        chunk = 1000
        parts = []
        for i in range(0, n_sims, chunk):
            part = sim.run_monte_carlo(n=min(chunk, n_sims - i))
            parts.append(part)
            completed = min(i + chunk, n_sims)
            progress.progress(completed / n_sims)
            status.text(f"Completed {completed:,} / {n_sims:,} simulations")

        odds = pd.concat(parts, ignore_index=True)
        odds = (
            odds.groupby("team", as_index=False)
            .agg(
                {
                    "team_key": "first",
                    "champion_pct": "mean",
                    "final_pct": "mean",
                    "semi_pct": "mean",
                    "qf_pct": "mean",
                    "exit_pct": "mean",
                }
            )
            .sort_values("champion_pct", ascending=False)
            .reset_index(drop=True)
        )

        teams_df = load_wc_teams()
        continent_map = dict(zip(teams_df["team"], teams_df["continent"]))
        odds["Continent"] = odds["team_key"].map(continent_map)

        top16 = odds.head(16).copy()
        fig = px.bar(
            top16,
            x="champion_pct",
            y="team",
            color="Continent",
            orientation="h",
            title="Top 16 Teams by Championship Probability",
            labels={"champion_pct": "Champion %", "team": "Team"},
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=600)
        st.plotly_chart(fig, use_container_width=True)

        table = odds.copy()
        table["Rank"] = range(1, len(table) + 1)
        table = table[
            [
                "Rank",
                "team",
                "Continent",
                "champion_pct",
                "final_pct",
                "semi_pct",
                "qf_pct",
                "exit_pct",
            ]
        ].rename(
            columns={
                "team": "Team",
                "champion_pct": "Champion%",
                "final_pct": "Final%",
                "semi_pct": "Semi%",
                "qf_pct": "QF%",
                "exit_pct": "Exit%",
            }
        )
        for col in ["Champion%", "Final%", "Semi%", "QF%", "Exit%"]:
            table[col] = table[col].map(lambda x: f"{x:.2f}")

        st.dataframe(table, use_container_width=True, hide_index=True)
        st.caption(
            "Monte Carlo simulation across 10,000 tournaments using "
            "Elo ratings, historical form, squad value & WC experience. "
            "Football is unpredictable - these are probabilities, not certainties."
        )


def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Match Predictor", "Tournament Simulator", "Championship Odds"],
    )

    if page == "Match Predictor":
        render_match_predictor()
    elif page == "Tournament Simulator":
        render_tournament_simulator()
    else:
        render_championship_odds()


if __name__ == "__main__":
    main()
