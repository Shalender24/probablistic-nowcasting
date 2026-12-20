import pandas as pd
import numpy as np

df_ef = pd.read_csv('outputs/metrics/earthformer_comparison_metrics.csv')
print('=== EARTHFORMER TARGET EVALUATION METRICS ===')
print(df_ef.to_string(index=False))

print('\n=== EARTHFORMER TRAINING SUMMARY ===')
for reg in ['earthformer_e1_baseline', 'earthformer_e2_pattern_aware', 'earthformer_e3_probabilistic']:
    log = pd.read_csv(f'outputs/logs/{reg}/train_log.csv')
    best_row = log.loc[log['val_loss'].idxmin()]
    print(f'-- {reg} --')
    print(f'  Total Epochs: {len(log)}, Best Epoch: {int(best_row["epoch"])}')
    print(f'  Best Val Loss: {best_row["val_loss"]:.5f}, Train Loss at best: {best_row["train_loss"]:.5f}')
    print(f'  Final Epoch Val Loss: {log.iloc[-1]["val_loss"]:.5f}, Train Loss: {log.iloc[-1]["train_loss"]:.5f}')
    print(f'  Avg Time/Epoch: {log["time_s"].mean():.1f}s, Total Training Time: {log["time_s"].sum()/60:.1f} mins')

print('\n=== COMPARISON WITH CONVLSTM ON TARGET (TENNESSEE) ===')
df_cl = pd.read_csv('outputs/metrics/target_test_aggregated.csv')
df_cl_filt = df_cl[df_cl['threshold'].isin([16.0, 74.0, 133.0]) & df_cl['lead_time_min'].isin([15, 30, 45, 60])]

for lead in [15, 30, 45, 60]:
    print(f'\n--- Lead Time: +{lead} min ---')
    print(f'{"Model/Regime":<25} | {"MAE":<8} | {"CSI-16":<8} | {"CSI-74":<8} | {"CSI-133":<8} | {"CRPS":<8}')
    print('-' * 75)
    
    # ConvLSTM rows
    for m in ['E0_persistence', 'E1_convlstm_baseline', 'E2_pattern_aware', 'E3_probabilistic']:
        m_rows = df_cl_filt[(df_cl_filt['model'] == m) & (df_cl_filt['lead_time_min'] == lead)]
        if not m_rows.empty:
            mae = m_rows['mae_mean'].values[0]
            csi16 = m_rows[m_rows['threshold'] == 16.0]['csi_mean'].values[0]
            csi74 = m_rows[m_rows['threshold'] == 74.0]['csi_mean'].values[0]
            csi133 = m_rows[m_rows['threshold'] == 133.0]['csi_mean'].values[0]
            crps = '-' # not saved in target_test_aggregated for convlstm
            print(f'{m:<25} | {mae:.4f}   | {csi16:.4f}   | {csi74:.4f}   | {csi133:.4f}   | {crps:<8}')
            
    # Earthformer rows
    for r in ['E0', 'E1', 'E2', 'E3']:
        ef_r = df_ef[(df_ef['regime'] == r) & (df_ef['lead_time_min'] == lead)]
        if not ef_r.empty:
            mae = ef_r['MAE'].values[0]
            csi16 = ef_r['CSI_16'].values[0]
            csi74 = ef_r['CSI_74'].values[0]
            csi133 = ef_r['CSI_133'].values[0]
            crps = f"{ef_r['CRPS'].values[0]:.4f}"
            name = f'Earthformer_{r}'
            print(f'{name:<25} | {mae:.4f}   | {csi16:.4f}   | {csi74:.4f}   | {csi133:.4f}   | {crps:<8}')
