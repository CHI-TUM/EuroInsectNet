import numpy as np
import pandas as pd


def directed_confusion_table(y_true, y_pred_bin, target_names,
                             min_n_A_noB=15, min_fp=1, min_n_A_only=10):
    """
    Gerichtete, baseline-korrigierte Confusion fuer Multi-Label-Daten.

    Notation: A = Species, die im Clip vorhanden ist (Ground Truth)
              B = Species, die vom Modell (falsch) vorhergesagt wird

    Fuer jedes Paar A -> B (A != B), jeweils nur Clips, in denen B NICHT vorhanden ist:
      fp_rate_with_A    = P(B vorhergesagt | A vorhanden, B nicht vorhanden)
      fp_rate_without_A = P(B vorhergesagt | A nicht vorhanden, B nicht vorhanden)
                          -> Baseline: wie oft ist B auch ohne A ein False Positive?
      delta     = fp_rate_with_A - fp_rate_without_A   (Hauptranking)
      RR        = fp_rate_with_A / fp_rate_without_A
      fp_rate_A_only    = P(B vorhergesagt | A ist das einzige Label im Clip)
                          -> "saubere" Confusion ohne Einfluss weiterer Species

    y_true, y_pred_bin: numpy-Arrays (n_samples, n_classes), Werte 0/1
    target_names: Klassennamen in derselben Spaltenreihenfolge

    Filter:
      min_n_A_noB  : mind. so viele Clips mit A vorhanden und B nicht vorhanden
      min_fp       : mind. so viele False Positives von B in diesen Clips
      min_n_A_only : mind. so viele Clips, in denen A das einzige Label ist
                     (sonst fp_rate_A_only = NaN)
    """
    # --- Vorbereitung ---
    T = np.asarray(y_true).astype(np.int64)        # (n_clips, n_species), 1 = vorhanden
    P = np.asarray(y_pred_bin).astype(np.int64)     # (n_clips, n_species), 1 = vorhergesagt
    n_species = T.shape[1]

    notT = 1 - T                                 # 1 = Species fehlt im Clip
    FP = notT * P                          # 1 = Species fehlt, wurde aber vorhergesagt

    # --- Clips mit A vorhanden, B nicht vorhanden ---
    # Eintrag [a, b] jeder Matrix: nur die Spalten a und b werden verrechnet.
    n_A_noB = T.T @ notT                         # Anzahl Clips: A da, B nicht da
    fp_B_given_A = T.T @ FP                 # davon Clips mit B vorhergesagt

    # --- Baseline: Clips ohne A und ohne B ---
    n_noA_noB = notT.T @ notT                      # Anzahl Clips: A nicht da, B nicht da
    fp_B_given_noA = notT.T @ FP              # davon Clips mit B vorhergesagt

    # --- Single-Label-Clips: A ist das einzige Label ---
    is_single_label = T.sum(axis=1) == 1           # Maske: Clips mit genau einer Species
    T_single = T[is_single_label]
    P_single = P[is_single_label]
    n_clips_A_only = T_single.sum(axis=0)          # pro A: Anzahl Single-Label-Clips
    fp_B_given_A_only = T_single.T @ P_single   # davon Clips mit B vorhergesagt
                                                       # (B fehlt automatisch, da A einziges Label)

    # --- Gesamtzahlen pro Species ---
    n_clips_with_species = T.sum(axis=0)           # Clips, die die Species enthalten
    fp_total_per_species = FP.sum(axis=0)       # alle False Positives der Species

    # --- Rates ---
    with np.errstate(divide="ignore", invalid="ignore"):   # Division durch 0 -> NaN/inf, ohne Warnung
        fp_rate_with_A = fp_B_given_A / n_A_noB
        fp_rate_without_A = fp_B_given_noA / n_noA_noB
        fp_rate_A_only = fp_B_given_A_only / n_clips_A_only[:, None]   # jede Zeile a durch n_clips_A_only[a]
        RR = fp_rate_with_A / fp_rate_without_A
    delta = fp_rate_with_A - fp_rate_without_A

    # --- Tabelle: eine Zeile pro Paar A -> B ---
    rows = []
    for a in range(n_species):
        for b in range(n_species):
            if a == b or n_A_noB[a, b] < min_n_A_noB or fp_B_given_A[a, b] < min_fp:
                continue
            rows.append({
                "species_A (present)": target_names[a],
                "species_B (false positive)": target_names[b],
                "n_clips_A": int(n_clips_with_species[a]),
                "n_clips_B": int(n_clips_with_species[b]),
                # Clips mit A, ohne B -> wie oft kam B trotzdem?
                "n_A_noB": int(n_A_noB[a, b]),
                "fp_B_given_A": int(fp_B_given_A[a, b]),
                "fp_rate_with_A": round(fp_rate_with_A[a, b], 3),
                # Baseline: Clips ohne A und ohne B
                "n_noA_noB": int(n_noA_noB[a, b]),
                "fp_rate_without_A": round(fp_rate_without_A[a, b], 4),
                # Vergleich mit Baseline
                "delta": round(delta[a, b], 3),
                "RR": (round(RR[a, b], 1)
                               if np.isfinite(RR[a, b]) else np.nan),
                # Single-Label-Analyse
                "n_clips_A_only": int(n_clips_A_only[a]),
                "fp_B_given_A_only": int(fp_B_given_A_only[a, b]),
                "fp_rate_A_only": (round(fp_rate_A_only[a, b], 3)
                                   if n_clips_A_only[a] >= min_n_A_only else np.nan),
                # Anteil an allen False Positives von B
                "fp_total_B": int(fp_total_per_species[b]),
                "share_of_B_fps_with_A": (round(fp_B_given_A[a, b] / fp_total_per_species[b], 3)
                                          if fp_total_per_species[b] > 0 else np.nan),
            })

    df = (pd.DataFrame(rows)
          .sort_values("delta", ascending=False)
          .reset_index(drop=True))
    return df


# ---------------------------------------------------------------------------
# Verwendung in deinem Skript:
#
#   from directed_confusion import directed_confusion_table
#
#   df_conf = directed_confusion_table(y_true, y_pred_bin, target_names,
#                                      min_n_A_noB=15, min_fp=1, min_n_A_only=10)
#   print(df_conf.head(20).to_string(index=False))
#   df_conf.to_csv("analysis/directed_confusion_cnn10.csv", index=False)
# ---------------------------------------------------------------------------