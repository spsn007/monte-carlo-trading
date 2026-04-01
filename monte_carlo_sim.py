import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def load_and_process_data(filepath='data.csv', risk_per_trade=2500):
    df = pd.read_csv(filepath, skiprows=2)
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=['Date', 'P&L'])
    df['P&L'] = pd.to_numeric(df['P&L'], errors='coerce')
    df = df.dropna(subset=['P&L'])
    df['R'] = df['P&L'] / risk_per_trade
    return df['R'].values

def run_simulation_path(
    r_multiples, 
    num_trades=65, 
    initial_capital=250000, 
    risk_pct=0.01,
    win_rate_modifier=None, 
    reward_modifier=1.0, 
    forced_streak_len=0,
    forced_streak_val=-1.0,
    degradation_trades=0,
    degradation_win_rate=None
):
    path_r = []
    wins = r_multiples[r_multiples > 0]
    losses = r_multiples[r_multiples <= 0]
    
    actual_win_rate = len(wins) / len(r_multiples)
    target_win_rate = win_rate_modifier if win_rate_modifier is not None else actual_win_rate
    
    for i in range(num_trades):
        is_degraded = False
        if degradation_trades > 0:
            start_deg = num_trades // 2 - degradation_trades // 2
            end_deg = start_deg + degradation_trades
            if start_deg <= i < end_deg:
                is_degraded = True
                
        current_win_rate = degradation_win_rate if is_degraded else target_win_rate
        
        is_win = np.random.rand() < current_win_rate
        
        if is_win:
            sampled_r = np.random.choice(wins) * reward_modifier
        else:
            sampled_r = np.random.choice(losses)
            
        path_r.append(sampled_r)
        
    if forced_streak_len > 0 and num_trades > forced_streak_len:
        start_idx = np.random.randint(0, num_trades - forced_streak_len + 1)
        for i in range(forced_streak_len):
            path_r[start_idx + i] = forced_streak_val
            
    equity = [initial_capital]
    peak = initial_capital
    max_dd_pct = 0.0
    max_dd_val = 0.0
    
    current_losing_streak = 0
    max_losing_streak = 0
    current_winning_streak = 0
    max_winning_streak = 0
    
    drawdowns = []
    
    in_drawdown = False
    dd_start_idx = -1
    dd_trough_val = initial_capital
    dd_trough_idx = -1
    
    for r in path_r:
        risk_amount = initial_capital * risk_pct
        trade_pl = r * risk_amount
        new_equity = equity[-1] + trade_pl
        equity.append(new_equity)
        
        if r <= 0:
            current_losing_streak += 1
            current_winning_streak = 0
            if current_losing_streak > max_losing_streak:
                max_losing_streak = current_losing_streak
        else:
            current_winning_streak += 1
            current_losing_streak = 0
            if current_winning_streak > max_winning_streak:
                max_winning_streak = current_winning_streak
                
        if new_equity >= peak:
            if in_drawdown:
                recovery_time = len(equity) - 1 - dd_trough_idx
                duration = len(equity) - 1 - dd_start_idx
                dd_depth_val = peak - dd_trough_val
                dd_depth_pct = dd_depth_val / peak
                drawdowns.append({
                    'depth_pct': dd_depth_pct,
                    'depth_val': dd_depth_val,
                    'duration': duration,
                    'recovery_time': recovery_time
                })
                in_drawdown = False
            peak = new_equity
            
        else:
            if not in_drawdown:
                in_drawdown = True
                dd_start_idx = len(equity) - 1
                dd_trough_val = new_equity
                dd_trough_idx = len(equity) - 1
            else:
                if new_equity < dd_trough_val:
                    dd_trough_val = new_equity
                    dd_trough_idx = len(equity) - 1
                    
            current_dd_val = peak - new_equity
            current_dd_pct = current_dd_val / peak
            
            if current_dd_pct > max_dd_pct:
                max_dd_pct = current_dd_pct
            if current_dd_val > max_dd_val:
                max_dd_val = current_dd_val
                
    if in_drawdown:
        dd_depth_val = peak - dd_trough_val
        dd_depth_pct = dd_depth_val / peak
        drawdowns.append({
            'depth_pct': dd_depth_pct,
            'depth_val': dd_depth_val,
            'duration': len(equity) - 1 - dd_start_idx,
            'recovery_time': np.nan 
        })
        
    return {
        'equity_curve': np.array(equity),
        'final_equity': equity[-1],
        'max_dd_pct': max_dd_pct,
        'max_dd_val': max_dd_val,
        'max_losing_streak': max_losing_streak,
        'max_winning_streak': max_winning_streak,
        'drawdowns': drawdowns
    }

def run_monte_carlo(
    r_multiples, 
    num_simulations=1000, 
    num_trades=65, 
    initial_capital=250000, 
    risk_pct=0.01,
    win_rate_modifier=None, 
    reward_modifier=1.0, 
    forced_streak_len=0,
    forced_streak_val=-1.0,
    degradation_trades=0,
    degradation_win_rate=None
):
    results = {
        'final_equities': [],
        'max_dd_pcts': [],
        'max_dd_vals': [],
        'max_losing_streaks': [],
        'max_winning_streaks': [],
        'avg_dd_pcts': [],
        'equity_curves': [],
        'recovery_times': []
    }
    
    for _ in range(num_simulations):
        sim_res = run_simulation_path(
            r_multiples, num_trades, initial_capital, risk_pct,
            win_rate_modifier, reward_modifier, forced_streak_len,
            forced_streak_val, degradation_trades, degradation_win_rate
        )
        
        results['final_equities'].append(sim_res['final_equity'])
        results['max_dd_pcts'].append(sim_res['max_dd_pct'])
        results['max_dd_vals'].append(sim_res['max_dd_val'])
        results['max_losing_streaks'].append(sim_res['max_losing_streak'])
        results['max_winning_streaks'].append(sim_res['max_winning_streak'])
        results['equity_curves'].append(sim_res['equity_curve'])
        
        if len(sim_res['drawdowns']) > 0:
            avg_dd_pct = np.mean([dd['depth_pct'] for dd in sim_res['drawdowns']])
            results['avg_dd_pcts'].append(avg_dd_pct)
            
            max_dd_obj = max(sim_res['drawdowns'], key=lambda x: x['depth_pct'])
            if not np.isnan(max_dd_obj['recovery_time']):
                results['recovery_times'].append(max_dd_obj['recovery_time'])
        else:
            results['avg_dd_pcts'].append(0.0)
            
    for k in results:
        if k != 'equity_curves':
            results[k] = np.array(results[k])
            
    return results

def aggregate_metrics(results):
    final_returns_pct = (results['final_equities'] - 250000) / 250000 * 100
    
    prob_dd_10 = np.mean(results['max_dd_pcts'] > 0.10) * 100
    prob_dd_15 = np.mean(results['max_dd_pcts'] > 0.15) * 100
    prob_ls_8 = np.mean(results['max_losing_streaks'] >= 8) * 100
    prob_ls_10 = np.mean(results['max_losing_streaks'] >= 10) * 100
    
    metrics = {
        'Worst Case Max DD (%)': np.max(results['max_dd_pcts']) * 100,
        'Worst Case Max DD (₹)': np.max(results['max_dd_vals']),
        'Median Max DD (%)': np.median(results['max_dd_pcts']) * 100,
        'Mean Average DD (%)': np.mean(results['avg_dd_pcts']) * 100,
        'Min Final Return (%)': np.min(final_returns_pct),
        'Median Final Return (%)': np.median(final_returns_pct),
        'Max Final Return (%)': np.max(final_returns_pct),
        'Max Losing Streak Observed': np.max(results['max_losing_streaks']),
        'Median Losing Streak': np.median(results['max_losing_streaks']),
        'Median Recovery Time (Trades)': np.median(results['recovery_times']) if len(results['recovery_times']) > 0 else np.nan,
        'Max Recovery Time (Trades)': np.max(results['recovery_times']) if len(results['recovery_times']) > 0 else np.nan,
        'Prob DD > 10%': prob_dd_10,
        'Prob DD > 15%': prob_dd_15,
        'Prob Losing Streak >= 8': prob_ls_8,
        'Prob Losing Streak >= 10': prob_ls_10,
    }
    return metrics

def execute_scenarios(r_multiples, num_simulations=1000):
    scenarios = {
        'Base_65': {'num_trades': 65},
        'Base_1000': {'num_trades': 1000},
        'A_WinRate_45_65': {'num_trades': 65, 'win_rate_modifier': 0.45},
        'A_WinRate_45_1000': {'num_trades': 1000, 'win_rate_modifier': 0.45},
        'B_Reduced_Reward_65': {'num_trades': 65, 'reward_modifier': 0.8},
        'B_Reduced_Reward_1000': {'num_trades': 1000, 'reward_modifier': 0.8},
        'C_Risk_1.5pct_65': {'num_trades': 65, 'risk_pct': 0.015},
        'C_Risk_2.0pct_65': {'num_trades': 65, 'risk_pct': 0.02},
        'D_Forced_Streak_10_65': {'num_trades': 65, 'forced_streak_len': 10, 'forced_streak_val': -1.0},
        'D_Forced_Streak_10_1000': {'num_trades': 1000, 'forced_streak_len': 10, 'forced_streak_val': -1.0},
        'E_Degradation_40WR_65': {'num_trades': 65, 'degradation_trades': 20, 'degradation_win_rate': 0.40},
        'E_Degradation_40WR_1000': {'num_trades': 1000, 'degradation_trades': 20, 'degradation_win_rate': 0.40},
    }
    
    all_results = {}
    all_metrics = {}
    
    for name, params in scenarios.items():
        print(f"Running scenario: {name}...")
        res = run_monte_carlo(
            r_multiples, 
            num_simulations=num_simulations, 
            num_trades=params.get('num_trades', 65),
            risk_pct=params.get('risk_pct', 0.01),
            win_rate_modifier=params.get('win_rate_modifier', None),
            reward_modifier=params.get('reward_modifier', 1.0),
            forced_streak_len=params.get('forced_streak_len', 0),
            forced_streak_val=params.get('forced_streak_val', -1.0),
            degradation_trades=params.get('degradation_trades', 0),
            degradation_win_rate=params.get('degradation_win_rate', None)
        )
        all_results[name] = res
        all_metrics[name] = aggregate_metrics(res)
        
    return all_results, all_metrics

def generate_report(all_results, all_metrics, filename="monte_carlo_results.md"):
    with open(filename, "w") as f:
        f.write("# Monte Carlo Simulation Results\n\n")
        
        for name, metrics in all_metrics.items():
            f.write(f"## Scenario: {name}\n")
            f.write("| Metric | Value |\n")
            f.write("|--------|-------|\n")
            for k, v in metrics.items():
                if isinstance(v, float):
                    f.write(f"| {k} | {v:.2f} |\n")
                else:
                    f.write(f"| {k} | {v} |\n")
            f.write("\n")
            
            plt.figure(figsize=(15, 5))
            
            plt.subplot(1, 2, 1)
            num_paths_to_plot = min(100, len(all_results[name]['equity_curves']))
            for idx in np.random.choice(len(all_results[name]['equity_curves']), num_paths_to_plot, replace=False):
                plt.plot(all_results[name]['equity_curves'][idx], alpha=0.1, color='blue')
            plt.title(f"{name}: Equity Curves (Sample of 100)")
            plt.xlabel("Trade Number")
            plt.ylabel("Equity (₹)")
            plt.grid(True, alpha=0.3)
            
            plt.subplot(1, 2, 2)
            sns.histplot(all_results[name]['max_dd_pcts'] * 100, bins=30, kde=True)
            plt.title(f"{name}: Max Drawdown Distribution (%)")
            plt.xlabel("Max Drawdown (%)")
            plt.ylabel("Frequency")
            
            plt.tight_layout()
            plot_filename = f"{name}_plot.png"
            plt.savefig(plot_filename)
            plt.close()
            
            f.write(f"![{name} Plot]({plot_filename})\n\n")
            
        print(f"Report generated: {filename}")

if __name__ == "__main__":
    r_multiples = load_and_process_data()
    print(f"Loaded {len(r_multiples)} trades.")
    all_results, all_metrics = execute_scenarios(r_multiples, num_simulations=2000)
    generate_report(all_results, all_metrics)
