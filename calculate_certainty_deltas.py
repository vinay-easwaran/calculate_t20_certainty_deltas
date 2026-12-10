import pandas as pd
import numpy as np
import duckdb
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

UNCHASEABLE_PLACEHOLDER = 99.0


def clean_expected_runs_to_score(expected_runs_to_score):
    cleaned = expected_runs_to_score
    if cleaned < 0:
        return 0
    return cleaned


def get_runs_left_to_get(row):
    runs_left_to_get = row.runs_chasing - row.running_total_score
    if runs_left_to_get <= 0:
        return 0
    return runs_left_to_get


def get_required_rpb(row):
    if row.running_legal_balls >= 120:
        return UNCHASEABLE_PLACEHOLDER
    balls_left = 120 - row.running_legal_balls
    return row.runs_left_to_get / balls_left


def get_empirically_adjusted_runs_left_to_get(row, empirical_runs_required_average):
    # if row.runs_left_to_get == 0:
    #     return 0
    return row.runs_left_to_get - empirical_runs_required_average.loc[row.running_legal_balls]


def get_empirically_adjusted_required_rpb(row, empirical_runs_required_average):
    if row.runs_left_to_get == 0:
        return 0
    if row.running_legal_balls >= 120:
        return UNCHASEABLE_PLACEHOLDER
    balls_left = 120 - row.running_legal_balls
    return row['required_rpb'] - (empirical_runs_required_average.loc[row.running_legal_balls] / balls_left)


def unchaseable_situation(row):
    runs_left_to_get, running_legal_balls = row.runs_left_to_get, row.running_legal_balls
    if runs_left_to_get > 0 and running_legal_balls >= 120:
        return 1
    balls_left = 120 - running_legal_balls
    required_rpb = runs_left_to_get / balls_left
    if required_rpb > 6:
        return 1
    return 0


def get_certainty_deltas(seasons: list, conn, save_instead_of_return=True):
    df = conn.execute("""WITH innings_summary AS (
  SELECT
    match_id,
    SUM(runs_total) AS innings_runs
  FROM balls
  WHERE innings = 1
  GROUP BY match_id
),
ball_details AS (
  SELECT
    b.match_id,
    m.season,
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
    ) AS running_total_wickets
  FROM balls b
  JOIN matches m ON b.match_id = m.match_id
  WHERE m.league = 'Indian Premier League' 
     OR m.league LIKE '%IPL%'
)
SELECT
  bd.match_id,
  bd.season,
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
  bd.running_total_score,
  bd.final_innings_score,
  bd.is_wicket,
  bd.running_total_wickets,
  CASE WHEN bd.innings = 2 THEN ins.innings_runs + 1 ELSE NULL END AS runs_chasing,
  CASE WHEN bd.team_batting = bd.match_winner THEN TRUE ELSE FALSE END AS batting_team_won
FROM ball_details bd
LEFT JOIN innings_summary ins ON bd.match_id = ins.match_id
ORDER BY 
  bd.match_id, 
  bd.innings, 
  bd.over, 
  bd.ball;""").df()
    first_innings = df[(df.innings_number == 1) & (df.season.isin(seasons))]
    second_innings = df[(df.innings_number == 2) & (df.season.isin(seasons))]

    # Remove canceled game
    first_innings = first_innings[
        first_innings['match_id'] != '1473495'
    ].copy()

    # first innings
    X_fi = first_innings[[
        'running_total_score',
        'running_legal_balls',
        'running_total_wickets',
        'final_innings_score',
    ]]
    y_fi = first_innings['batting_team_won']

    expected_runs_regressor = HistGradientBoostingRegressor(random_state=19,
                                                            monotonic_cst=[-1, -1],
                                                            min_samples_leaf=200)
    resources_burned_features = ['running_legal_balls', 'running_total_wickets']

    expected_runs_regressor.fit(X_fi[resources_burned_features],
                                X_fi['final_innings_score'] - X_fi['running_total_score'])

    X_fi['expected_runs_to_score'] = expected_runs_regressor.predict(X_fi[resources_burned_features])
    X_fi['xR'] = X_fi['expected_runs_to_score'].apply(clean_expected_runs_to_score)

    X_fi['xS'] = X_fi['running_total_score'] + X_fi['xR']

    mean_first_innings_score = first_innings['final_innings_score'].mean()  # for centering

    X_fi_wp = np.asarray(first_innings["final_innings_score"] - mean_first_innings_score).reshape(
        -1, 1
    )
    y_fi_wp = first_innings["batting_team_won"]

    first_innings_wp_regressor = LogisticRegression(random_state=19).fit(X_fi_wp, y_fi_wp)

    X_fi_eval = np.asarray(X_fi["xS"] - mean_first_innings_score).reshape(-1, 1)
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
        'running_legal_balls',
        'running_total_wickets',
        'runs_chasing',
        'final_innings_score',
    ]].copy()
    y_si = second_innings['batting_team_won']

    X_si['runs_left_to_get'] = X_si.apply(get_runs_left_to_get, axis=1)

    # only winning situations
    empirical_runs_required_average = X_si[X_si.final_innings_score >= X_si.runs_chasing].groupby(
        ['running_legal_balls']).agg(
        runs_left_to_get=('runs_left_to_get', 'mean')
    )

    X_si['required_rpb'] = X_si.apply(get_required_rpb, axis=1)
    X_si['empirically_adjusted_runs_left_to_get'] = X_si.apply(get_empirically_adjusted_runs_left_to_get,
                                                               axis=1,
                                                               empirical_runs_required_average=empirical_runs_required_average)
    X_si['empirically_adjusted_required_rpb'] = X_si.apply(get_empirically_adjusted_required_rpb,
                                                           axis=1,
                                                           empirical_runs_required_average=empirical_runs_required_average)

    second_innings_wp_regressor = LogisticRegression(random_state=19)
    current_situation_features = ['running_legal_balls', 'running_total_wickets', 'runs_left_to_get',
                                  'empirically_adjusted_runs_left_to_get',
                                  'empirically_adjusted_required_rpb']
    second_innings_wp_regressor.fit(X_si[current_situation_features], y_si)

    X_si_eval = X_si[current_situation_features].to_numpy()
    wp = second_innings_wp_regressor.predict_proba(X_si_eval)[:, 1]

    successful_chase_mask = X_si['runs_left_to_get'] <= 0
    all_out_mask = (~successful_chase_mask) & (X_si['running_total_wickets'] >= 10)
    unsuccessful_chase_mask = X_si.apply(unchaseable_situation, axis=1)

    wp = np.where(successful_chase_mask, 1.0, wp)
    wp = np.where(all_out_mask, 0.0, wp)
    # wp = np.where(unsuccessful_chase_mask, 0.0, wp)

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