import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression


def clean_expected_runs_to_score(row):
    cleaned = row.expected_runs_to_score
    if cleaned < 0:
        return 0
    if row.balls_remaining == 0:
        return 0
    return cleaned


def get_runs_left_to_get(row):
    runs_left_to_get = row.runs_chasing - row.running_total_score
    if runs_left_to_get <= 0:
        return 0
    return runs_left_to_get


# pass the connection to t20_cricket.duckdb as the second parameter
def get_certainty_deltas(seasons: list, conn, save_instead_of_return=True):
    df = conn.execute("""
    WITH innings_base AS (
  SELECT
    b.match_id,
    m.season,
    m.method,
    b.innings,
    b.over,
    b.ball,
    b.batter,
    b.bowler,
    b.team_batting,
    b.team_bowling,
    b.runs_total,
    m.winner AS match_winner,
    CASE WHEN b.wicket_kind IS NOT NULL THEN 1 ELSE 0 END AS is_wicket,
    CASE WHEN COALESCE(b.extras_wides, 0) = 0 AND COALESCE(b.extras_noballs, 0) = 0 THEN 1 ELSE 0 END AS is_legal_ball,
    CASE WHEN COALESCE(b.extras_noballs, 0) > 0 THEN 1 ELSE 0 END AS is_noball,
    SUM(CASE WHEN COALESCE(b.extras_wides, 0) = 0 AND COALESCE(b.extras_noballs, 0) = 0 THEN 1 ELSE 0 END) OVER (
      PARTITION BY b.match_id, b.innings 
      ORDER BY b.over, b.ball 
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_legal_balls,
    SUM(CASE WHEN COALESCE(b.extras_wides, 0) = 0 AND COALESCE(b.extras_noballs, 0) = 0 THEN 1 ELSE 0 END) OVER (
      PARTITION BY b.match_id, b.innings
    ) AS total_legal_balls,
    SUM(b.runs_total) OVER (
      PARTITION BY b.match_id, b.innings 
      ORDER BY b.over, b.ball 
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total_score,
    SUM(b.runs_total) OVER (
      PARTITION BY b.match_id, b.innings
    ) AS final_innings_score,
    SUM(CASE WHEN b.wicket_kind IS NOT NULL THEN 1 ELSE 0 END) OVER (
      PARTITION BY b.match_id, b.innings 
      ORDER BY b.over, b.ball 
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total_wickets,
    SUM(CASE WHEN b.wicket_kind IS NOT NULL THEN 1 ELSE 0 END) OVER (
      PARTITION BY b.match_id, b.innings
    ) AS total_innings_wickets
  FROM balls b
  JOIN matches m ON b.match_id = m.match_id
  WHERE m.league = 'Indian Premier League' 
     OR m.league LIKE '%IPL%'
),
first_innings_summary AS (
  SELECT
    match_id,
    MAX(final_innings_score) AS innings_runs,
    MAX(
      CASE
        WHEN total_innings_wickets < 10 AND total_legal_balls < 120
          THEN total_legal_balls
        ELSE 120
      END
    ) AS first_innings_length
  FROM innings_base
  WHERE innings = 1
  GROUP BY match_id
)
SELECT
  bd.match_id,
  bd.season,
  bd.method,
  bd.batter,
  bd.bowler,
  bd.team_batting,
  bd.team_bowling,
  bd.innings AS innings_number,
  bd.over AS over_number,
  bd.ball AS ball_number,
  bd.runs_total AS result_of_the_ball,
  bd.is_legal_ball,
  bd.is_noball,
  bd.running_legal_balls,
  CASE
    WHEN bd.innings = 1
      THEN fi.first_innings_length
    WHEN bd.innings = 2
      THEN LEAST(
        fi.first_innings_length,
        CASE
          WHEN bd.total_innings_wickets < 10
           AND bd.total_legal_balls < 120
           AND bd.final_innings_score < (fi.innings_runs + 1)
            THEN bd.total_legal_balls
          ELSE 120
        END
      )
    ELSE 120
  END AS innings_length,
  bd.running_total_score,
  bd.final_innings_score,
  bd.is_wicket,
  bd.running_total_wickets,
  CASE WHEN bd.innings = 2 THEN fi.innings_runs + 1 ELSE NULL END AS runs_chasing,
  CASE WHEN bd.team_batting = bd.match_winner THEN TRUE ELSE FALSE END AS batting_team_won
FROM innings_base bd
LEFT JOIN first_innings_summary fi ON bd.match_id = fi.match_id
ORDER BY 
  bd.match_id, 
  bd.innings, 
  bd.over, 
  bd.ball;
    """).df()

    df['balls_remaining'] = df['innings_length'] - df['running_legal_balls']

    # Remove canceled game
    df = df[
        df['match_id'] != '1473495'
        ].copy()

    first_innings = df[(df.innings_number == 1) & (df.season.isin(seasons))]
    second_innings = df[(df.innings_number == 2) & (df.season.isin(seasons))]

    # first innings
    X_fi = first_innings[[
        'innings_length',
        'running_total_score',
        'balls_remaining',
        'running_total_wickets',
        'final_innings_score',
        'running_legal_balls'
    ]]

    X_fi_train = X_fi[~(X_fi.innings_length < 120)]
    expected_runs_regressor = HistGradientBoostingRegressor(random_state=19,
                                                            monotonic_cst=[1, -1],
                                                            min_samples_leaf=200)
    resources_burned_features = ['balls_remaining', 'running_total_wickets']

    expected_runs_regressor.fit(X_fi_train[resources_burned_features],
                                X_fi_train['final_innings_score'] - X_fi_train['running_total_score'])

    X_fi['expected_runs_to_score'] = expected_runs_regressor.predict(X_fi[resources_burned_features])
    X_fi['xR'] = X_fi.apply(clean_expected_runs_to_score, axis=1)

    X_fi['xS'] = X_fi['running_total_score'] + X_fi['xR']

    mean_first_innings_score = X_fi_train['final_innings_score'].mean()  # for centering
    mean_first_innings_score_at_juncture = X_fi.groupby('running_legal_balls').agg(
        running_total_score=('running_total_score', 'mean')
    )

    fi_one = first_innings[first_innings.innings_length >= 120].drop_duplicates('match_id').copy()
    X_fi_wp = np.asarray(fi_one["final_innings_score"] - mean_first_innings_score).reshape(
        -1, 1
    )
    y_fi_wp = fi_one["batting_team_won"]

    first_innings_wp_regressor = LogisticRegression(random_state=19).fit(X_fi_wp, y_fi_wp)

    X_fi_eval = np.asarray(
        X_fi["xS"] - X_fi['innings_length'].map(mean_first_innings_score_at_juncture['running_total_score'])
    ).reshape(-1, 1) # above/below par calculated as a function of innings length
    wp = first_innings_wp_regressor.predict_proba(X_fi_eval)[:, 1]

    first_innings["xS"] = X_fi["xS"]
    first_innings["batting_team_confidence_score"] = (
            100 * wp
    )

    first_innings['delta'] = first_innings.groupby('match_id')['xS'].diff()
    first_innings['certainty_delta'] = first_innings.groupby('match_id')[
        'batting_team_confidence_score'].diff()

    # second innings

    X_si = second_innings[[
        'running_total_score',
        'balls_remaining',
        'running_total_wickets',
        'runs_chasing',
        'final_innings_score',
        'method'
    ]].copy()
    dls_chases = (X_si['method'] == 'D/L')
    y_si = second_innings['batting_team_won']

    X_si['runs_left_to_get'] = X_si.apply(get_runs_left_to_get, axis=1)

    # only winning situations
    empirical_runs_required_average = X_si[(~dls_chases) & (X_si.final_innings_score >= X_si.runs_chasing)].groupby(
        ['balls_remaining']).agg(
        runs_left_to_get=('runs_left_to_get', 'mean')
    )

    balls_left = X_si['balls_remaining'].clip(lower=1)  # prevents division by 0
    par_left = X_si['balls_remaining'].map(empirical_runs_required_average['runs_left_to_get'])
    X_si['deficit_z'] = (X_si['runs_left_to_get'] - par_left) / np.sqrt(balls_left)  # to prevent probability jumps
    # when fewer balls remain
    X_si['wickets_remaining'] = 10 - X_si['running_total_wickets']

    second_innings_wp_regressor = LogisticRegression(random_state=19)
    current_situation_features = ['runs_left_to_get', 'deficit_z',
                                  'wickets_remaining']
    finished_chases = (X_si['runs_left_to_get'] <= 0 | (X_si['running_total_wickets'] >= 10) | (
            X_si['balls_remaining'] <= 0))
    second_innings_wp_regressor.fit(X_si[current_situation_features][~(finished_chases | dls_chases)],
                                    y_si[~(finished_chases | dls_chases)])

    X_si_eval = X_si[current_situation_features].to_numpy()
    wp = second_innings_wp_regressor.predict_proba(X_si_eval)[:, 1]

    successful_chase_mask = X_si['runs_left_to_get'] <= 0
    all_out_mask = (~successful_chase_mask) & (X_si['running_total_wickets'] >= 10)
    failed_chase_mask = (~successful_chase_mask) & (X_si['balls_remaining'] <= 0)

    wp = np.where(successful_chase_mask, 1.0, wp)
    wp = np.where(all_out_mask, 0.0, wp)
    wp = np.where(failed_chase_mask, 0.0, wp)

    second_innings["batting_team_confidence_score"] = (
            100 * wp
    )

    second_innings['certainty_delta'] = second_innings[(
            second_innings.running_legal_balls > 0
    )].groupby('match_id')['batting_team_confidence_score'].diff()

    matches_this_cycle = pd.concat([first_innings, second_innings], ignore_index=True)
    if save_instead_of_return:
        cycle_string = ','.join(seasons)
        matches_this_cycle.to_csv(f'wp_deltas-{cycle_string}.csv', index=False)
    else:
        return matches_this_cycle
