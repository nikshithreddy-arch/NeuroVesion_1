# NeuroVision Repository Inventory
- **Generated (UTC):** 2026-12-12 19:16:47 UTC
- **Workspace Path:** `/home/nik/codes/projects/nuro_vision_new/repo_master`
- **Mode:** Read-only inspection

## 1. Repository State
- **Branch:** `master`
- **HEAD:** `03e24efbe713e9b1d6b325348f49566efbc97c25`
- **Subject:** Deploy verified Step 3 Conformer (b32q_linear_head_s42, ep 29) and normalize MVNN session lookup
### Remotes
```
origin	https://github.com/nikshithreddy-arch/NeuroVesion_1.git (fetch)
origin	https://github.com/nikshithreddy-arch/NeuroVesion_1.git (push)
```
### Status
```
(empty)
```
### Recent Commits
```
03e24ef Deploy verified Step 3 Conformer (b32q_linear_head_s42, ep 29) and normalize MVNN session lookup
83e1bd2 Cap OpenMP threads and thumbnail cache to reduce Streamlit Cloud RAM
bce1b1f Configure Streamlit Cloud deployment with release assets and precomputed insights
a17646c Add Docker deployment config, benchmark_lite export, and Visual Gallery
aca44aa version 2
```

## 2. File Inventory (excluding .git, .venv, __pycache__)
```
.dockerignore
.gitignore
.streamlit/config.toml
Dockerfile
README.md
app.py
artifacts/best.pt
artifacts/gallery_features.npz
artifacts/insights_rank_table.csv
artifacts/mvnn_whitening.npz
artifacts/test_metrics_signal_averaged.json
artifacts_backup_original/test_metrics_signal_averaged.json
artifacts_backup_repro22/test_metrics_signal_averaged.json
configs/ablations/step1_preprocessing.yaml
configs/ablations/step2_vision.yaml
configs/ablations/step3_regularization.yaml
configs/ablations/step3b_confirm.yaml
configs/ablations/step4_architectures.yaml
configs/phase1.yaml
configs/phase1_repro.yaml
configs/repro_cpu.yaml
data/benchmark_lite.npz
data/sample_eeg.npy
data/sample_sailboat_avg.npy
data/test_eeg.npy
data/test_images/aircraft_carrier_06s.jpg
data/test_images/antelope_01b.jpg
data/test_images/backscratcher_01b.jpg
data/test_images/balance_beam_04s.jpg
data/test_images/banana_09s.jpg
data/test_images/baseball_bat_10s.jpg
data/test_images/basil_05s.jpg
data/test_images/basketball_05s.jpg
data/test_images/bassoon_01b.jpg
data/test_images/baton4_05s.jpg
data/test_images/batter_01b.jpg
data/test_images/beaver_04s.jpg
data/test_images/bench_01b.jpg
data/test_images/bike_22s.jpg
data/test_images/birthday_cake_01b.jpg
data/test_images/blowtorch_08s.jpg
data/test_images/boat_01b.jpg
data/test_images/bok_choy_03s.jpg
data/test_images/bonnet_08s.jpg
data/test_images/bottle_opener_13s.jpg
data/test_images/brace_08s.jpg
data/test_images/bread_19s.jpg
data/test_images/breadbox_01b.jpg
data/test_images/bug_08s.jpg
data/test_images/buggy_07s.jpg
data/test_images/bullet_01s.jpg
data/test_images/bun_01b.jpg
data/test_images/bush_07s.jpg
data/test_images/calamari_01b.jpg
data/test_images/candlestick_04s.jpg
data/test_images/cart_09s.jpg
data/test_images/cashew_01b.jpg
data/test_images/cat_01b.jpg
data/test_images/caterpillar_03s.jpg
data/test_images/cd_player_02s.jpg
data/test_images/chain_01b.jpg
data/test_images/chaps_18s.jpg
data/test_images/cheese_06s.jpg
data/test_images/cheetah_05s.jpg
data/test_images/chest2_02s.jpg
data/test_images/chime_08s.jpg
data/test_images/chopsticks_11s.jpg
data/test_images/cleat_09s.jpg
data/test_images/cleaver_07s.jpg
data/test_images/coat_01b.jpg
data/test_images/cobra_01b.jpg
data/test_images/coconut_01b.jpg
data/test_images/coffee_bean_01b.jpg
data/test_images/coffeemaker_13s.jpg
data/test_images/cookie_09s.jpg
data/test_images/cordon_bleu_08s.jpg
data/test_images/coverall_06s.jpg
data/test_images/crab_17s.jpg
data/test_images/creme_brulee_01b.jpg
data/test_images/crepe_18s.jpg
data/test_images/crib_14n.jpg
data/test_images/croissant_06s.jpg
data/test_images/crow_11s.jpg
data/test_images/cruise_ship_03s.jpg
data/test_images/crumb_12s.jpg
data/test_images/cupcake_11s.jpg
data/test_images/dagger_06s.jpg
data/test_images/dalmatian_12s.jpg
data/test_images/dessert_01b.jpg
data/test_images/dragonfly_01b.jpg
data/test_images/dreidel_01b.jpg
data/test_images/drum_01b.jpg
data/test_images/duffel_bag_03s.jpg
data/test_images/eagle_06s.jpg
data/test_images/eel_02s.jpg
data/test_images/egg_12s.jpg
data/test_images/elephant_11n.jpg
data/test_images/espresso_01b.jpg
data/test_images/face_mask_12s.jpg
data/test_images/ferry_06s.jpg
data/test_images/flamingo_05s.jpg
data/test_images/folder_11s.jpg
data/test_images/fork_07s.jpg
data/test_images/freezer_04s.jpg
data/test_images/french_horn_03s.jpg
data/test_images/fruit_01b.jpg
data/test_images/garlic_12n.jpg
data/test_images/glove_11s.jpg
data/test_images/golf_cart_06s.jpg
data/test_images/gondola_11s.jpg
data/test_images/goose_02s.jpg
data/test_images/gopher_09s.jpg
data/test_images/gorilla_18s.jpg
data/test_images/grasshopper_06s.jpg
data/test_images/grenade_03s.jpg
data/test_images/hamburger_01s.jpg
data/test_images/hammer_08s.jpg
data/test_images/handbrake_08s.jpg
data/test_images/headscarf_03s.jpg
data/test_images/highchair_04s.jpg
data/test_images/hoodie_08s.jpg
data/test_images/hummingbird_01b.jpg
data/test_images/ice_cube_11s.jpg
data/test_images/ice_pack_01b.jpg
data/test_images/jeep_05s.jpg
data/test_images/jelly_bean_06s.jpg
data/test_images/jukebox_01n.jpg
data/test_images/kettle_03n.jpg
data/test_images/kneepad_12s.jpg
data/test_images/ladle_13s.jpg
data/test_images/lamb_01b.jpg
data/test_images/lampshade_05s.jpg
data/test_images/laundry_basket_12s.jpg
data/test_images/lettuce_05n.jpg
data/test_images/lightning_bug_11s.jpg
data/test_images/manatee_05s.jpg
data/test_images/marijuana_13s.jpg
data/test_images/meatloaf_12s.jpg
data/test_images/metal_detector_02s.jpg
data/test_images/minivan_17s.jpg
data/test_images/modem_04s.jpg
data/test_images/mosquito_02s.jpg
data/test_images/muff_12s.jpg
data/test_images/music_box_06s.jpg
data/test_images/mussel_11s.jpg
data/test_images/nightstand_05s.jpg
data/test_images/okra_14n.jpg
data/test_images/omelet_10s.jpg
data/test_images/onion_10s.jpg
data/test_images/orange_07s.jpg
data/test_images/orchid_05s.jpg
data/test_images/ostrich_03s.jpg
data/test_images/pajamas_13s.jpg
data/test_images/panther_01b.jpg
data/test_images/paperweight_07s.jpg
data/test_images/pear_01b.jpg
data/test_images/pepper1_14s.jpg
data/test_images/pheasant_20s.jpg
data/test_images/pickax_05s.jpg
data/test_images/pie_18s.jpg
data/test_images/pigeon_05s.jpg
data/test_images/piglet_02s.jpg
data/test_images/pocket_04s.jpg
data/test_images/pocketknife_01b.jpg
data/test_images/popcorn_07s.jpg
data/test_images/popsicle_04s.jpg
data/test_images/possum_05s.jpg
data/test_images/pretzel_01b.jpg
data/test_images/pug_09s.jpg
data/test_images/punch2_14s.jpg
data/test_images/purse_06s.jpg
data/test_images/radish_10s.jpg
data/test_images/raspberry_10n.jpg
data/test_images/recorder_14s.jpg
data/test_images/rhinoceros_09s.jpg
data/test_images/robot_02s.jpg
data/test_images/rooster_03s.jpg
data/test_images/rug_09s.jpg
data/test_images/sailboat_05s.jpg
data/test_images/sandal_03s.jpg
data/test_images/sandpaper_08s.jpg
data/test_images/sausage_04s.jpg
data/test_images/scallion_04s.jpg
data/test_images/scallop_02s.jpg
data/test_images/scooter_07s.jpg
data/test_images/seagull_09s.jpg
data/test_images/seaweed_07s.jpg
data/test_images/seed_07s.jpg
data/test_images/skateboard_01b.jpg
data/test_images/sled_10s.jpg
data/test_images/sleeping_bag_01b.jpg
data/test_images/slide_04s.jpg
data/test_images/slingshot_07s.jpg
data/test_images/snowshoe_04s.jpg
data/test_images/spatula_08s.jpg
data/test_images/spoon_04s.jpg
data/test_images/station_wagon_04s.jpg
data/test_images/stethoscope_11s.jpg
data/test_images/stim-test001_image.jpg
data/test_images/stim-test002_image.jpg
data/test_images/stim-test003_image.jpg
data/test_images/stim-test004_image.jpg
data/test_images/stim-test005_image.jpg
data/test_images/stim-test006_image.jpg
data/test_images/stim-test007_image.jpg
data/test_images/stim-test008_image.jpg
data/test_images/stim-test009_image.jpg
data/test_images/stim-test010_image.jpg
data/test_images/stim-test011_image.jpg
data/test_images/stim-test012_image.jpg
data/test_images/stim-test013_image.jpg
data/test_images/stim-test014_image.jpg
data/test_images/stim-test015_image.jpg
data/test_images/stim-test016_image.jpg
data/test_images/stim-test017_image.jpg
data/test_images/stim-test018_image.jpg
data/test_images/stim-test019_image.jpg
data/test_images/stim-test020_image.jpg
data/test_images/stim-test021_image.jpg
data/test_images/stim-test022_image.jpg
data/test_images/stim-test023_image.jpg
data/test_images/stim-test024_image.jpg
data/test_images/stim-test025_image.jpg
data/test_images/stim-test026_image.jpg
data/test_images/stim-test027_image.jpg
data/test_images/stim-test028_image.jpg
data/test_images/stim-test029_image.jpg
data/test_images/stim-test030_image.jpg
data/test_images/stim-test031_image.jpg
data/test_images/stim-test032_image.jpg
data/test_images/stim-test033_image.jpg
data/test_images/stim-test034_image.jpg
data/test_images/stim-test035_image.jpg
data/test_images/stim-test036_image.jpg
data/test_images/stim-test037_image.jpg
data/test_images/stim-test038_image.jpg
data/test_images/stim-test039_image.jpg
data/test_images/stim-test040_image.jpg
data/test_images/stim-test041_image.jpg
data/test_images/stim-test042_image.jpg
data/test_images/stim-test043_image.jpg
data/test_images/stim-test044_image.jpg
data/test_images/stim-test045_image.jpg
data/test_images/stim-test046_image.jpg
data/test_images/stim-test047_image.jpg
data/test_images/stim-test048_image.jpg
data/test_images/stim-test049_image.jpg
data/test_images/stim-test050_image.jpg
data/test_images/stim-test051_image.jpg
data/test_images/stim-test052_image.jpg
data/test_images/stim-test053_image.jpg
data/test_images/stim-test054_image.jpg
data/test_images/stim-test055_image.jpg
data/test_images/stim-test056_image.jpg
data/test_images/stim-test057_image.jpg
data/test_images/stim-test058_image.jpg
data/test_images/stim-test059_image.jpg
data/test_images/stim-test060_image.jpg
data/test_images/stim-test061_image.jpg
data/test_images/stim-test062_image.jpg
data/test_images/stim-test063_image.jpg
data/test_images/stim-test064_image.jpg
data/test_images/stim-test065_image.jpg
data/test_images/stim-test066_image.jpg
data/test_images/stim-test067_image.jpg
data/test_images/stim-test068_image.jpg
data/test_images/stim-test069_image.jpg
data/test_images/stim-test070_image.jpg
data/test_images/stim-test071_image.jpg
data/test_images/stim-test072_image.jpg
data/test_images/stim-test073_image.jpg
data/test_images/stim-test074_image.jpg
data/test_images/stim-test075_image.jpg
data/test_images/stim-test076_image.jpg
data/test_images/stim-test077_image.jpg
data/test_images/stim-test078_image.jpg
data/test_images/stim-test079_image.jpg
data/test_images/stim-test080_image.jpg
data/test_images/stim-test081_image.jpg
data/test_images/stim-test082_image.jpg
data/test_images/stim-test083_image.jpg
data/test_images/stim-test084_image.jpg
data/test_images/stim-test085_image.jpg
data/test_images/stim-test086_image.jpg
data/test_images/stim-test087_image.jpg
data/test_images/stim-test088_image.jpg
data/test_images/stim-test089_image.jpg
data/test_images/stim-test090_image.jpg
data/test_images/stim-test091_image.jpg
data/test_images/stim-test092_image.jpg
data/test_images/stim-test093_image.jpg
data/test_images/stim-test094_image.jpg
data/test_images/stim-test095_image.jpg
data/test_images/stim-test096_image.jpg
data/test_images/stim-test097_image.jpg
data/test_images/stim-test098_image.jpg
data/test_images/stim-test099_image.jpg
data/test_images/stim-test100_image.jpg
data/test_images/stim-test101_image.jpg
data/test_images/stim-test102_image.jpg
data/test_images/stim-test103_image.jpg
data/test_images/stim-test104_image.jpg
data/test_images/stim-test105_image.jpg
data/test_images/stim-test106_image.jpg
data/test_images/stim-test107_image.jpg
data/test_images/stim-test108_image.jpg
data/test_images/stim-test109_image.jpg
data/test_images/stim-test110_image.jpg
data/test_images/stim-test111_image.jpg
data/test_images/stim-test112_image.jpg
data/test_images/stim-test113_image.jpg
data/test_images/stim-test114_image.jpg
data/test_images/stim-test115_image.jpg
data/test_images/stim-test116_image.jpg
data/test_images/stim-test117_image.jpg
data/test_images/stim-test118_image.jpg
data/test_images/stim-test119_image.jpg
data/test_images/stim-test120_image.jpg
data/test_images/stim-test121_image.jpg
data/test_images/stim-test122_image.jpg
data/test_images/stim-test123_image.jpg
data/test_images/stim-test124_image.jpg
data/test_images/stim-test125_image.jpg
data/test_images/stim-test126_image.jpg
data/test_images/stim-test127_image.jpg
data/test_images/stim-test128_image.jpg
data/test_images/stim-test129_image.jpg
data/test_images/stim-test130_image.jpg
data/test_images/stim-test131_image.jpg
data/test_images/stim-test132_image.jpg
data/test_images/stim-test133_image.jpg
data/test_images/stim-test134_image.jpg
data/test_images/stim-test135_image.jpg
data/test_images/stim-test136_image.jpg
data/test_images/stim-test137_image.jpg
data/test_images/stim-test138_image.jpg
data/test_images/stim-test139_image.jpg
data/test_images/stim-test140_image.jpg
data/test_images/stim-test141_image.jpg
data/test_images/stim-test142_image.jpg
data/test_images/stim-test143_image.jpg
data/test_images/stim-test144_image.jpg
data/test_images/stim-test145_image.jpg
data/test_images/stim-test146_image.jpg
data/test_images/stim-test147_image.jpg
data/test_images/stim-test148_image.jpg
data/test_images/stim-test149_image.jpg
data/test_images/stim-test150_image.jpg
data/test_images/stim-test151_image.jpg
data/test_images/stim-test152_image.jpg
data/test_images/stim-test153_image.jpg
data/test_images/stim-test154_image.jpg
data/test_images/stim-test155_image.jpg
data/test_images/stim-test156_image.jpg
data/test_images/stim-test157_image.jpg
data/test_images/stim-test158_image.jpg
data/test_images/stim-test159_image.jpg
data/test_images/stim-test160_image.jpg
data/test_images/stim-test161_image.jpg
data/test_images/stim-test162_image.jpg
data/test_images/stim-test163_image.jpg
data/test_images/stim-test164_image.jpg
data/test_images/stim-test165_image.jpg
data/test_images/stim-test166_image.jpg
data/test_images/stim-test167_image.jpg
data/test_images/stim-test168_image.jpg
data/test_images/stim-test169_image.jpg
data/test_images/stim-test170_image.jpg
data/test_images/stim-test171_image.jpg
data/test_images/stim-test172_image.jpg
data/test_images/stim-test173_image.jpg
data/test_images/stim-test174_image.jpg
data/test_images/stim-test175_image.jpg
data/test_images/stim-test176_image.jpg
data/test_images/stim-test177_image.jpg
data/test_images/stim-test178_image.jpg
data/test_images/stim-test179_image.jpg
data/test_images/stim-test180_image.jpg
data/test_images/stim-test181_image.jpg
data/test_images/stim-test182_image.jpg
data/test_images/stim-test183_image.jpg
data/test_images/stim-test184_image.jpg
data/test_images/stim-test185_image.jpg
data/test_images/stim-test186_image.jpg
data/test_images/stim-test187_image.jpg
data/test_images/stim-test188_image.jpg
data/test_images/stim-test189_image.jpg
data/test_images/stim-test190_image.jpg
data/test_images/stim-test191_image.jpg
data/test_images/stim-test192_image.jpg
data/test_images/stim-test193_image.jpg
data/test_images/stim-test194_image.jpg
data/test_images/stim-test195_image.jpg
data/test_images/stim-test196_image.jpg
data/test_images/stim-test197_image.jpg
data/test_images/stim-test198_image.jpg
data/test_images/stim-test199_image.jpg
data/test_images/stim-test200_image.jpg
data/test_images/strawberry_09n.jpg
data/test_images/submarine_09s.jpg
data/test_images/suit_13s.jpg
data/test_images/t-shirt_15s.jpg
data/test_images/table_07s.jpg
data/test_images/taillight_08s.jpg
data/test_images/tape_recorder_01b.jpg
data/test_images/television_12s.jpg
data/test_images/tiara_07s.jpg
data/test_images/tick_06s.jpg
data/test_images/tomato_sauce_02s.jpg
data/test_images/tongs_12s.jpg
data/test_images/tool_10s.jpg
data/test_images/top_hat_13s.jpg
data/test_images/treadmill_11s.jpg
data/test_images/tube_top_11s.jpg
data/test_images/turkey_01s.jpg
data/test_images/unicycle_10s.jpg
data/test_images/vise_11s.jpg
data/test_images/volleyball_10s.jpg
data/test_images/wallpaper_01b.jpg
data/test_images/walnut_02s.jpg
data/test_images/wheat_05n.jpg
data/test_images/wheelchair_02s.jpg
data/test_images/windshield_09s.jpg
data/test_images/wine_05s.jpg
data/test_images/wok_12s.jpg
data/test_trial_image_mapping.csv
kaggle/README_KAGGLE.md
kaggle/neurovision_step1.ipynb
kaggle/neurovision_step2.ipynb
kaggle/neurovision_study.ipynb
packages.txt
pytest.ini
requirements.txt
scripts/build_epochs.py
scripts/cache_features.py
scripts/check_dataset.py
scripts/diagnose_training.py
scripts/evaluate.py
scripts/export_app_artifacts.py
scripts/export_benchmark_lite.py
scripts/inspect_dataset.py
scripts/make_kaggle_upload.py
scripts/run_ablation.py
src/__init__.py
src/data/__init__.py
src/data/channels.py
src/data/eeg_dataset.py
src/data/epoch_view.py
src/data/event_parser.py
src/data/mvnn.py
src/data/preprocessing.py
src/data/synthetic.py
src/evaluation/__init__.py
src/evaluation/faiss_index.py
src/evaluation/metrics.py
src/evaluation/retrieval.py
src/evaluation/signal_averaged.py
src/inference/__init__.py
src/inference/eeg_input.py
src/inference/insights.py
src/inference/pipeline.py
src/models/__init__.py
src/models/aligner.py
src/models/eeg_conformer.py
src/models/eeg_encoder.py
src/models/eegnet_encoder.py
src/models/projection_head.py
src/models/spatial_gnn.py
src/models/subject_adversary.py
src/training/__init__.py
src/training/ablation.py
src/training/losses.py
src/training/train_alignment.py
src/utils/__init__.py
src/utils/config.py
src/utils/logging.py
src/utils/seed.py
src/vision/__init__.py
src/vision/cache_embeddings.py
src/vision/clip_features.py
src/vision/dinov2_features.py
src/vision/image_projection.py
tests/test_ablation.py
tests/test_alignment_training.py
tests/test_eeg_preprocessing.py
tests/test_eeg_upload.py
tests/test_epoch_view.py
tests/test_insights.py
tests/test_losses_metrics.py
tests/test_models.py
tests/test_mvnn.py
tests/test_pairing.py
tests/test_preprocessing_synthetic.py
tests/test_real_data_path_integration.py
tests/test_real_layouts.py
tests/test_step0_recipe.py
tests/test_step1_views.py
tests/test_step2_vision.py
tests/test_step3_regularization.py
tests/test_stimuli_and_cache.py
tests/test_vision_pipeline.py
```

## 3. Checkpoint Inventory
| Path | Size (Bytes) | SHA-256 | Modified (UTC) |
|---|---:|---|---|
| `artifacts/best.pt` | 17476407 | `8d2fd2c1927610ba952938151d6c66bb2701ce2e9feb2a6a1dfd12d529769cd3` | 2026-12-12 17:35:28 |

### Special Checkpoint Pattern Check
- `v2`: `src/vision/dinov2_features.py`
- `b32q`: *MISSING / NONE FOUND*
- `linear_head`: *MISSING / NONE FOUND*
- `gnn_conformer`: *MISSING / NONE FOUND*
- `best.pt`: `artifacts/best.pt`

## 4. Experiment Configs (YAML/YML/TOML)
### `.streamlit/config.toml`
```yaml
# NeuroVision app theme (read automatically by `streamlit run app.py` from the project folder).
[theme]
base = "light"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F3F4F6"
textColor = "#111827"
primaryColor = "#2563EB"
```
### `configs/ablations/step1_preprocessing.yaml`
```yaml
# Step 1 - preprocessing ablations (one change at a time vs. the best.pt recipe).
#
# 0. One-time superset build (wide window, no z-score; every variant below is a view of it):
#      python scripts/build_epochs.py --config configs/phase1_repro.yaml \
#          --epoch-start -0.2 --epoch-end 1.0 --normalization none --processed-dir data/processed_wide
# 1. Check the plan, then run (resumable - rerun the same command after an interruption):
#      python scripts/run_ablation.py configs/ablations/step1_preprocessing.yaml --dry-run
#      python scripts/run_ablation.py configs/ablations/step1_preprocessing.yaml
#    Quick first pass (1 seed, fewer epochs):
#      python scripts/run_ablation.py configs/ablations/step1_preprocessing.yaml --seeds 42 --epochs 30
# 2. Read results/step1_preprocessing/summary.md

study: step1_preprocessing
base_config: configs/phase1_repro.yaml
reference: ref
seeds: [42, 43, 44]

common:
  dataset.processed_dir: data/processed_wide
  # Default view = exactly the original pipeline: -0.1..0.8 s, 63 channels, per-trial z-score.
  preprocessing.view:
    tmin: -0.1
    tmax: 0.8
    channels: all
    normalization: trial_zscore

variants:
  - name: ref                  # == best.pt preprocessing (trial z-score, -0.1..0.8 s, 63 ch, MVNN)
    overrides: {}

  - name: no_zscore            # keep baseline correction, let MVNN do the scaling (Gifford et al. pipeline)
    overrides:
      preprocessing.view.normalization: none

  - name: win_0_1000           # 0..1.0 s, the window used by NICE / ATM / UBP (250 samples)
    overrides:
      preprocessing.view.tmin: 0.0
      preprocessing.view.tmax: 1.0

  - name: post17               # 17 occipito-parietal channels (NICE / ATM / UBP)
    overrides:
      preprocessing.view.channels: posterior17

  - name: no_mvnn              # how much does whitening contribute?
    overrides:
      preprocessing.mvnn.enabled: false

  - name: combo_literature     # all three literature choices together
    overrides:
      preprocessing.view.normalization: none
      preprocessing.view.tmin: 0.0
      preprocessing.view.tmax: 1.0
      preprocessing.view.channels: posterior17
```
### `configs/ablations/step2_vision.yaml`
```yaml
# Step 2 - image features (one change at a time vs. the current setup).
#
# Feature caches (built once each; ~minutes on a GPU, hours on a laptop CPU):
#   python scripts/cache_features.py --config configs/phase1_repro.yaml --embeddings-dir data/emb/b32q --clip-model ViT-B-32 --clip-pretrained openai --quickgelu
#   python scripts/cache_features.py --config configs/phase1_repro.yaml --embeddings-dir data/emb/l14  --clip-model ViT-L-14 --clip-pretrained openai --quickgelu
#   python scripts/cache_features.py --config configs/phase1_repro.yaml --embeddings-dir data/emb/h14  --clip-model ViT-H-14 --clip-pretrained laion2b_s32b_b79k
# (On Kaggle, kaggle/neurovision_step2.ipynb builds them from the `caches` list below.)
#
#   python scripts/run_ablation.py configs/ablations/step2_vision.yaml --seeds 42
#
# Step 1 result (seed 42): the current preprocessing (-0.1..0.8 s, 63 ch, trial z-score, MVNN) beat every
# alternative on the test set, so it stays. Validation is now split by concept (zero-shot, like the test).

study: step2_vision
base_config: configs/phase1_repro.yaml
reference: ref
seeds: [42, 43, 44]
cache_root: data/emb               # "@cache:<name>" below means <cache_root>/<name>

caches:                            # read by the Kaggle notebook to build the feature sets
  b32q: {clip_model: ViT-B-32, clip_pretrained: openai, quickgelu: true}
  l14:  {clip_model: ViT-L-14, clip_pretrained: openai, quickgelu: true}
  h14:  {clip_model: ViT-H-14, clip_pretrained: laion2b_s32b_b79k, quickgelu: false}

common:
  dataset.processed_dir: data/processed_wide
  training.val_split: concept      # validate on unseen concepts, like the zero-shot test set
  preprocessing.view:              # Step 1 winner = the original pipeline
    tmin: -0.1
    tmax: 0.8
    channels: all
    normalization: trial_zscore

variants:
  - name: ref                      # current features: CLIP ViT-B/32 (GELU mismatch) + DINOv2-S, MLP head
    overrides: {}

  - name: b32_quickgelu            # same model, correct activation for the OpenAI weights
    overrides:
      dataset.embeddings_dir: "@cache:b32q"

  - name: l14                      # CLIP ViT-L/14 (OpenAI), 768-d
    overrides:
      dataset.embeddings_dir: "@cache:l14"

  - name: h14                      # OpenCLIP ViT-H/14 (LAION-2B), 1024-d - the encoder NICE / ATM use
    overrides:
      dataset.embeddings_dir: "@cache:h14"

  - name: h14_clip_only            # does DINOv2 still add anything next to a strong CLIP?
    overrides:
      dataset.embeddings_dir: "@cache:h14"
      vision.features: clip

  - name: h14_linear_head          # smaller image head (the current MLP head may overfit)
    overrides:
      dataset.embeddings_dir: "@cache:h14"
      vision.image_head: linear
```
### `configs/ablations/step3_regularization.yaml`
```yaml
# Step 3 - fight overfitting (validation peaks ~epoch 15-20 while training accuracy keeps rising).
# One change at a time vs. `ref` = the best setup so far.
#
#   python scripts/run_ablation.py configs/ablations/step3_regularization.yaml --seeds 42
#   (Kaggle: kaggle/neurovision_study.ipynb with STUDY = "configs/ablations/step3_regularization.yaml")
#
# Base = Step 2 winner (seed 42): OpenCLIP ViT-H/14 features + linear image head
#   (test top-1 23.5 / top-5 54.5 / top-10 72.0, median rank 4; best validation score too).
# Kaggle: attach the Step 2 notebook's output as an input - it contains the built feature caches (emb/).

study: step3_regularization
base_config: configs/phase1_repro.yaml
reference: ref
seeds: [42, 43, 44]
cache_root: data/emb

caches:                            # same definitions as Step 2 (built / reused by the Kaggle notebook)
  b32q: {clip_model: ViT-B-32, clip_pretrained: openai, quickgelu: true}
  l14:  {clip_model: ViT-L-14, clip_pretrained: openai, quickgelu: true}
  h14:  {clip_model: ViT-H-14, clip_pretrained: laion2b_s32b_b79k, quickgelu: false}

common:
  dataset.processed_dir: data/processed_wide
  dataset.embeddings_dir: "@cache:h14"
  vision.image_head: linear
  training.val_split: concept
  preprocessing.view: {tmin: -0.1, tmax: 0.8, channels: all, normalization: trial_zscore}

variants:
  - name: ref
    overrides: {}

  - name: ema                      # validate / keep an exponential moving average of the weights
    overrides:
      training.ema_decay: 0.999

  - name: wd_high                  # 0.003 -> 0.05
    overrides:
      training.weight_decay: 0.05

  - name: dropout_high             # encoder 0.4 -> 0.5, image head 0.2 -> 0.5
    overrides:
      eeg_model.conformer.dropout: 0.5
      vision.image_dropout: 0.5      # (no effect with the linear head: it has no dropout)

  - name: small_conformer          # 5.3 M -> ~1 M parameters (d_model 256 -> 128, depth 4 -> 2)
    overrides:
      eeg_model.conformer.d_model: 128
      eeg_model.conformer.depth: 2
      eeg_model.conformer.num_heads: 4

  - name: aug_strong               # noise 0.015 -> 0.05, shift 12 -> 25 samples, channel drop 0.2 -> 0.5
    overrides:
      training.augment_noise_std: 0.05
      training.augment_max_shift: 25
      training.augment_channel_drop_p: 0.5

  - name: avg_more                 # repeat-averaging probability 0.5 -> 0.8
    overrides:
      training.train_avg_prob: 0.8

  # ---- two Step 2 follow-ups (is it the head or the features?) ----
  - name: b32q_linear_head         # QuickGELU-fixed B/32 features with the linear head
    overrides:
      dataset.embeddings_dir: "@cache:b32q"

  - name: h14_linear_clip_only     # winner without DINOv2
    overrides:
      vision.features: clip
```
### `configs/ablations/step3b_confirm.yaml`
```yaml
# Step 3b - confirm the best candidates with 3 seeds before choosing the final model.
#
# Step 3 (seed 42) showed: the linear image head is what matters; CLIP B/32 (QuickGELU) + DINOv2-S was best
# (val 0.134, test top-1 26.0 / top-5 58.0 / top-10 75.0); stronger augmentation and more dropout looked
# slightly helpful (within single-seed noise). This round checks those with seeds 42, 43, 44.
#
# Kaggle: kaggle/neurovision_study.ipynb with STUDY = "configs/ablations/step3b_confirm.yaml".
# 12 runs x ~30-50 min: run SEEDS=[42, 43] first, then SEEDS=[44] with the first output attached (resume).

study: step3b_confirm
base_config: configs/phase1_repro.yaml
reference: h14_linear
seeds: [42, 43, 44]
cache_root: data/emb

caches:
  b32q: {clip_model: ViT-B-32, clip_pretrained: openai, quickgelu: true}
  h14:  {clip_model: ViT-H-14, clip_pretrained: laion2b_s32b_b79k, quickgelu: false}

common:
  dataset.processed_dir: data/processed_wide
  vision.image_head: linear
  training.val_split: concept
  preprocessing.view: {tmin: -0.1, tmax: 0.8, channels: all, normalization: trial_zscore}

variants:
  - name: h14_linear               # Step 2 winner / Step 3 reference
    overrides:
      dataset.embeddings_dir: "@cache:h14"

  - name: b32q_linear              # Step 3 best
    overrides:
      dataset.embeddings_dir: "@cache:b32q"

  - name: b32q_linear_reg          # + stronger augmentation + encoder dropout 0.5
    overrides:
      dataset.embeddings_dir: "@cache:b32q"
      training.augment_noise_std: 0.05
      training.augment_max_shift: 25
      training.augment_channel_drop_p: 0.5
      eeg_model.conformer.dropout: 0.5

  - name: h14_linear_reg
    overrides:
      dataset.embeddings_dir: "@cache:h14"
      training.augment_noise_std: 0.05
      training.augment_max_shift: 25
      training.augment_channel_drop_p: 0.5
      eeg_model.conformer.dropout: 0.5
```
### `configs/ablations/step4_architectures.yaml`
```yaml
# Step 4 - EEG encoder architectures on the final recipe.
#
# Recipe = Step 3b's leading candidate: CLIP B/32 (QuickGELU) + DINOv2-S features, linear image head,
# stronger augmentation, encoder dropout 0.5, concept-level validation.
# (If Step 3b's third seed changes the winner, only `common` below needs updating.)
#
# Kaggle: kaggle/neurovision_study.ipynb with STUDY = "configs/ablations/step4_architectures.yaml".
# Attach the Step 3 / 3b output (has emb/b32q). Internet ON: the GNN needs torch_geometric + mne installed.

study: step4_architectures
base_config: configs/phase1_repro.yaml
reference: conformer
seeds: [42, 43, 44]
cache_root: data/emb
requires: [torch_geometric, mne]   # installed by the Kaggle notebook if missing

caches:
  b32q: {clip_model: ViT-B-32, clip_pretrained: openai, quickgelu: true}

common:
  dataset.processed_dir: data/processed_wide
  dataset.embeddings_dir: "@cache:b32q"
  vision.image_head: linear
  training.val_split: concept
  training.augment_noise_std: 0.05
  training.augment_max_shift: 25
  training.augment_channel_drop_p: 0.5
  eeg_model.conformer.dropout: 0.5
  preprocessing.view: {tmin: -0.1, tmax: 0.8, channels: all, normalization: trial_zscore}

variants:
  - name: conformer                # current encoder: temporal + depthwise-spatial conv, 4 transformer layers
    overrides: {}

  - name: eegnet                   # compact CNN (~30 k params), same optimiser settings
    overrides:
      eeg_model.encoder_type: eegnet

  - name: eegnet_lr1e-3            # EEGNet usually trains at a higher LR (it was stable at 1e-3 in the tests)
    overrides:
      eeg_model.encoder_type: eegnet
      training.learning_rate: 1.0e-3

  - name: gnn_conformer            # graph attention over the electrode layout, then the same transformer
    overrides:
      eeg_model.encoder_type: gnn_conformer
```
### `configs/phase1.yaml`
```yaml
# NeuroVision Phase 1 Configuration: EEG-to-Image Retrieval Baseline (THINGS-EEG2)

# Dataset & Directories
dataset:
  # Relative to the project root. Point these at your local copy (or keep a machine-specific
  # copy of this file outside git). Layout expected: <bids_root>/<subject>/<session>/eeg/*.bdf
  # Windows paths use forward slashes. bids_root is the folder that CONTAINS sub-01/ses-0X/eeg
  # (C:/things_eeg2/sub-01/sub-01/ses-01/eeg on this machine).
  bids_root: "C:/things_eeg2/sub-01"
  stimuli_dir: "C:/things_eeg2/sub-01/stimuli"
  stimuli_tsv: "C:/things_eeg2/sub-01/stimuli/stimuli.tsv"
  training_zip: "C:/things_eeg2/sub-01/stimuli/training_images.zip"   # optional; used only if present
  training_images_dir: "C:/things_eeg2/sub-01/stimuli/training_images_full"
  test_images_dir: "C:/things_eeg2/sub-01/stimuli/test_images"        # if absent, images are found by file name under stimuli_dir
  processed_dir: "data/processed"
  embeddings_dir: "data/embeddings"
  splits_dir: "data/splits"
  subject: "sub-01"
  session: "ses-01"
  # Optional: train on several subjects/sessions (needed for subject-adversarial learning).
  # Precedence: `sessions` list > `session` > every session found in processed_dir.
  subjects: null                  # e.g. ["sub-01", "sub-02"]
  sessions: null                  # e.g. ["ses-01", "ses-02"]

# EEG Preprocessing
preprocessing:
  original_sfreq: 1000.0
  target_sfreq: 250.0
  filter_low: 0.5
  filter_high: 40.0
  notch_freq: 50.0
  epoch_start: -0.1          # seconds relative to stimulus onset
  epoch_end: 0.8             # seconds relative to stimulus onset (total 0.9s = 225 samples @ 250Hz)
  baseline_start: -0.1       # baseline start
  baseline_end: 0.0          # baseline end
  normalization: "trial_zscore" # trial-wise channel z-score: (x - mean) / std
                                # NOTE: re-centres each channel on the full-epoch mean, which makes
                                # the baseline correction above a no-op. Use "none" to keep it.
  expected_channels: 63
  mvnn:                         # multivariate noise normalisation (src/data/mvnn.py)
    enabled: false
    shrinkage: "auto"           # "auto" (Ledoit-Wolf) or a float in [0, 1]
    max_epochs_per_session: 3000  # training epochs sampled per session to estimate the covariance

# Vision Branch (Frozen Encoders & Projection)
vision:
  dinov2_model: "dinov2_vits14"   # 384-dim feature vector
  clip_model: "ViT-B/32"          # 512-dim feature vector (openai / open_clip)
  # NOTE: OpenAI CLIP weights were trained with QuickGELU. "ViT-B-32" + "openai" runs them with plain
  # GELU (open_clip warns "QuickGELU mismatch"), so features differ slightly from the real model.
  # Kept for compatibility with artifacts/best.pt and the cached features; use "ViT-B-32-quickgelu"
  # whenever features are re-cached (Step 2), then retrain.
  clip_pretrained: "openai"
  dinov2_dim: 384
  clip_dim: 512
  fused_dim: 896                  # 384 + 512
  image_embed_dim: 512            # shared multimodal embedding dimension
  cache_batch_size: 64

# EEG Encoder & Projection Head
eeg_model:
  encoder_type: "eegnet"          # eegnet | conformer | gnn_conformer
  in_channels: 63
  in_samples: 225                 # 0.9s @ 250Hz
  temporal_filters: 16
  temporal_kernel_size: 32        # ~128 ms receptive field @ 250 Hz
  spatial_depth: 2
  separable_filters: 32
  separable_kernel_size: 16
  dropout: 0.25
  eeg_rep_dim: 256
  eeg_embed_dim: 512              # matches image_embed_dim
  conformer:                      # used by 'conformer' and 'gnn_conformer'
    d_model: 64
    depth: 3
    num_heads: 4
    ff_mult: 4
    dropout: 0.25
    temporal_filters: 40          # conformer only
    temporal_kernel: 25           # conformer only (100 ms @ 250 Hz)
    pool_kernel: 25               # conformer only
    pool_stride: 5                # conformer only
  gnn:                            # used by 'gnn_conformer'
    conv_type: "gatv2"            # gatv2 | gat | gcn
    knn: 6                        # electrode graph: k nearest neighbours
    node_dim: 16
    layers: 2
    heads: 4
    temporal_kernel: 25
    pool_kernel: 15
    pool_stride: 5
    electrodes_tsv: null          # optional BIDS electrodes.tsv (name,x,y,z); else MNE standard_1005

# Training & Contrastive Objective
training:
  batch_size: 64
  learning_rate: 1.0e-4
  weight_decay: 1.0e-4
  epochs: 30
  temperature: 0.07               # InfoNCE temperature
```
### `configs/phase1_repro.yaml`
```yaml
# Reproduction recipe for artifacts/best.pt (conformer_20260926_202431, sub-01, best epoch 14).
#
# Model / optimiser values below are copied from the config stored *inside* best.pt.
# The switches marked (*) come from test_metrics_signal_averaged.json; their exact semantics
# lived in the Kaggle notebook, which is not in the repo, so they are reimplemented here
# (see src/training/train_alignment.py). Expect close-to, not bit-identical, numbers.
#
#   python scripts/build_epochs.py   --config configs/phase1_repro.yaml     # all sessions of sub-01
#   python scripts/cache_features.py --config configs/phase1_repro.yaml
#   python -m src.training.train_alignment --config configs/phase1_repro.yaml --run-name repro_s42
#   python scripts/evaluate.py --checkpoint checkpoints/repro_s42/best.pt --config configs/phase1_repro.yaml

dataset:
  # Windows paths use forward slashes. bids_root is the folder that CONTAINS sub-01/ses-0X/eeg
  # (C:/things_eeg2/sub-01/sub-01/ses-01/eeg on this machine).
  bids_root: "C:/things_eeg2/sub-01"
  stimuli_dir: "C:/things_eeg2/sub-01/stimuli"
  stimuli_tsv: "C:/things_eeg2/sub-01/stimuli/stimuli.tsv"
  training_zip: "C:/things_eeg2/sub-01/stimuli/training_images.zip"   # optional; used only if present
  training_images_dir: "C:/things_eeg2/sub-01/stimuli/training_images_full"
  test_images_dir: "C:/things_eeg2/sub-01/stimuli/test_images"        # if absent, images are found by file name under stimuli_dir
  processed_dir: "data/processed"
  embeddings_dir: "data/embeddings"
  splits_dir: "data/splits"
  subject: "sub-01"
  session: null                   # null -> use every processed session (ses-01..ses-04)
  subjects: ["sub-01"]
  sessions: null

preprocessing:
  original_sfreq: 1000.0
  target_sfreq: 250.0
  filter_low: 0.5
  filter_high: 40.0
  notch_freq: 50.0
  epoch_start: -0.1
  epoch_end: 0.8
  baseline_start: -0.1
  baseline_end: 0.0
  normalization: "trial_zscore"   # kept to match best.pt (Step 1 tests "none")
  expected_channels: 63
  mvnn:                           # (*) USE_MVNN
    enabled: true
    shrinkage: "auto"
    max_epochs_per_session: 3000

vision:
  dinov2_model: "dinov2_vits14"
  clip_model: "ViT-B-32"
  # NOTE: OpenAI CLIP weights were trained with QuickGELU. "ViT-B-32" + "openai" runs them with plain
  # GELU (open_clip warns "QuickGELU mismatch"), so features differ slightly from the real model.
  # Kept for compatibility with artifacts/best.pt and the cached features; use "ViT-B-32-quickgelu"
  # whenever features are re-cached (Step 2), then retrain.
  clip_pretrained: "openai"
  dinov2_dim: 384
  clip_dim: 512
  fused_dim: 896
  image_embed_dim: 512
  cache_batch_size: 32

eeg_model:
  encoder_type: "conformer"
  in_channels: 63
  in_samples: 225
  eeg_rep_dim: 512
  eeg_embed_dim: 512
  temporal_filters: 16
  temporal_kernel_size: 32
  spatial_depth: 2
  separable_filters: 32
  separable_kernel_size: 16
  dropout: 0.25
  conformer:
    d_model: 256
    depth: 4
    num_heads: 8
    ff_mult: 4
    dropout: 0.4
    temporal_filters: 40
    temporal_kernel: 25
    pool_kernel: 25
    pool_stride: 5
    depthwise_spatial: true       # (*) SPATIAL_DEPTHWISE
  gnn:
    conv_type: "gatv2"
    knn: 6
    node_dim: 16
    layers: 2
    heads: 4
    temporal_kernel: 25
    pool_kernel: 15
    pool_stride: 5
    electrodes_tsv: null

training:
  batch_size: 256
  learning_rate: 1.0e-4
  weight_decay: 0.003
  epochs: 60
  temperature: 0.07
```
### `configs/repro_cpu.yaml`
```yaml
# Reproduction recipe for artifacts/best.pt (conformer_20260926_202431, sub-01, best epoch 14).
#
# Model / optimiser values below are copied from the config stored *inside* best.pt.
# The switches marked (*) come from test_metrics_signal_averaged.json; their exact semantics
# lived in the Kaggle notebook, which is not in the repo, so they are reimplemented here
# (see src/training/train_alignment.py). Expect close-to, not bit-identical, numbers.
#
#   python scripts/build_epochs.py   --config configs/phase1_repro.yaml     # all sessions of sub-01
#   python scripts/cache_features.py --config configs/phase1_repro.yaml
#   python -m src.training.train_alignment --config configs/phase1_repro.yaml --run-name repro_s42
#   python scripts/evaluate.py --checkpoint checkpoints/repro_s42/best.pt --config configs/phase1_repro.yaml

dataset:
  # Windows paths use forward slashes. bids_root is the folder that CONTAINS sub-01/ses-0X/eeg
  # (C:/things_eeg2/sub-01/sub-01/ses-01/eeg on this machine).
  bids_root: "C:/things_eeg2/sub-01"
  stimuli_dir: "C:/things_eeg2/sub-01/stimuli"
  stimuli_tsv: "C:/things_eeg2/sub-01/stimuli/stimuli.tsv"
  training_zip: "C:/things_eeg2/sub-01/stimuli/training_images.zip"   # optional; used only if present
  training_images_dir: "C:/things_eeg2/sub-01/stimuli/training_images_full"
  test_images_dir: "C:/things_eeg2/sub-01/stimuli/test_images"        # if absent, images are found by file name under stimuli_dir
  processed_dir: "data/processed"
  embeddings_dir: "data/embeddings"
  splits_dir: "data/splits"
  subject: "sub-01"
  session: null                   # null -> use every processed session (ses-01..ses-04)
  subjects: ["sub-01"]
  sessions: null

preprocessing:
  original_sfreq: 1000.0
  target_sfreq: 250.0
  filter_low: 0.5
  filter_high: 40.0
  notch_freq: 50.0
  epoch_start: -0.1
  epoch_end: 0.8
  baseline_start: -0.1
  baseline_end: 0.0
  normalization: "trial_zscore"   # kept to match best.pt (Step 1 tests "none")
  expected_channels: 63
  mvnn:                           # (*) USE_MVNN
    enabled: true
    shrinkage: "auto"
    max_epochs_per_session: 3000

vision:
  dinov2_model: "dinov2_vits14"
  clip_model: "ViT-B-32"
  # NOTE: OpenAI CLIP weights were trained with QuickGELU. "ViT-B-32" + "openai" runs them with plain
  # GELU (open_clip warns "QuickGELU mismatch"), so features differ slightly from the real model.
  # Kept for compatibility with artifacts/best.pt and the cached features; use "ViT-B-32-quickgelu"
  # whenever features are re-cached (Step 2), then retrain.
  clip_pretrained: "openai"
  dinov2_dim: 384
  clip_dim: 512
  fused_dim: 896
  image_embed_dim: 512
  cache_batch_size: 32

eeg_model:
  encoder_type: "conformer"
  in_channels: 63
  in_samples: 225
  eeg_rep_dim: 512
  eeg_embed_dim: 512
  temporal_filters: 16
  temporal_kernel_size: 32
  spatial_depth: 2
  separable_filters: 32
  separable_kernel_size: 16
  dropout: 0.25
  conformer:
    d_model: 256
    depth: 4
    num_heads: 8
    ff_mult: 4
    dropout: 0.4
    temporal_filters: 40
    temporal_kernel: 25
    pool_kernel: 25
    pool_stride: 5
    depthwise_spatial: true       # (*) SPATIAL_DEPTHWISE
  gnn:
    conv_type: "gatv2"
    knn: 6
    node_dim: 16
    layers: 2
    heads: 4
    temporal_kernel: 25
    pool_kernel: 15
    pool_stride: 5
    electrodes_tsv: null

training:
  batch_size: 256
  learning_rate: 1.0e-4
  weight_decay: 0.003
  epochs: 60
  temperature: 0.07
```

## 5. Metric Files (JSON/CSV)
### `artifacts/insights_rank_table.csv` (20475 bytes)
```
image,concept,rank,true_score,top1_image,top1_concept,top1_score
possum_05s.jpg,00142_possum,1,0.4805030822753906,possum_05s.jpg,00142_possum,0.4805030822753906
jelly_bean_06s.jpg,00101_jelly_bean,1,0.4791593551635742,jelly_bean_06s.jpg,00101_jelly_bean,0.4791593551635742
chaps_18s.jpg,00037_chaps,1,0.4755248427391052,chaps_18s.jpg,00037_chaps,0.4755248427391052
robot_02s.jpg,00151_robot,1,0.45249003171920776,robot_02s.jpg,00151_robot,0.45249003171920776
seaweed_07s.jpg,00162_seaweed,1,0.45083391666412354,seaweed_07s.jpg,00162_seaweed,0.45083391666412354
rooster_03s.jpg,00152_rooster,1,0.4474695026874542,rooster_03s.jpg,00152_rooster,0.4474695026874542
bonnet_08s.jpg,00019_bonnet,1,0.4351615309715271,bonnet_08s.jpg,00019_bonnet,0.4351615309715271
sandpaper_08s.jpg,00156_sandpaper,1,0.4295698404312134,sandpaper_08s.jpg,00156_sandpaper,0.4295698404312134
hoodie_08s.jpg,00096_hoodie,1,0.42796799540519714,hoodie_08s.jpg,00096_hoodie,0.42796799540519714
grasshopper_06s.jpg,00089_grasshopper,1,0.4133402705192566,grasshopper_06s.jpg,00089_grasshopper,0.4133402705192566
music_box_06s.jpg,00119_music_box,1,0.4126974940299988,music_box_06s.jpg,00119_music_box,0.4126974940299988
jukebox_01n.jpg,00102_jukebox,1,0.4099571704864502,jukebox_01n.jpg,00102_jukebox,0.4099571704864502
snowshoe_04s.jpg,00169_snowshoe,1,0.4065406322479248,snowshoe_04s.jpg,00169_snowshoe,0.4065406322479248
coffeemaker_13s.jpg,00049_coffeemaker,1,0.4046792984008789,coffeemaker_13s.jpg,00049_coffeemaker,0.4046792984008789
cat_01b.jpg,00033_cat,1,0.39832988381385803,cat_01b.jpg,00033_cat,0.39832988381385803
tube_top_11s.jpg,00189_tube_top,1,0.39685285091400146,tube_top_11s.jpg,00189_tube_top,0.39685285091400146
glove_11s.jpg,00083_glove,1,0.3904191255569458,glove_11s.jpg,00083_glove,0.3904191255569458
lettuce_05n.jpg,00109_lettuce,1,0.3894171118736267,lettuce_05n.jpg,00109_lettuce,0.3894171118736267
walnut_02s.jpg,00195_walnut,1,0.3825123906135559,walnut_02s.jpg,00195_walnut,0.3825123906135559
spatula_08s.jpg,00170_spatula,1,0.37853121757507324,spatula_08s.jpg,00170_spatula,0.37853121757507324
cruise_ship_03s.jpg,00059_cruise_ship,1,0.3773675560951233,cruise_ship_03s.jpg,00059_cruise_ship,0.3773675560951233
ice_cube_11s.jpg,00098_ice_cube,1,0.3760104775428772,ice_cube_11s.jpg,00098_ice_cube,0.3760104775428772
lamb_01b.jpg,00106_lamb,1,0.369820237159729,lamb_01b.jpg,00106_lamb,0.369820237159729
meatloaf_12s.jpg,00113_meatloaf,1,0.36843782663345337,meatloaf_12s.jpg,00113_meatloaf,0.36843782663345337
coconut_01b.jpg,00047_coconut,1,0.3675907850265503,coconut_01b.jpg,00047_coconut,0.3675907850265503
raspberry_10n.jpg,00148_raspberry,1,0.3655908405780792,raspberry_10n.jpg,00148_raspberry,0.3655908405780792
radish_10s.jpg,00147_radish,1,0.36408624053001404,radish_10s.jpg,00147_radish,0.36408624053001404
espresso_01b.jpg,00073_espresso,1,0.3616526126861572,espresso_01b.jpg,00073_espresso,0.3616526126861572
freezer_04s.jpg,00079_freezer,1,0.3562162518501282,freezer_04s.jpg,00079_freezer,0.3562162518501282
basketball_05s.jpg,00008_basketball,1,0.3550663888454437,basketball_05s.jpg,00008_basketball,0.3550663888454437
cheese_06s.jpg,00038_cheese,1,0.35466039180755615,cheese_06s.jpg,00038_cheese,0.35466039180755615
handbrake_08s.jpg,00093_handbrake,1,0.35188063979148865,handbrake_08s.jpg,00093_handbrake,0.35188063979148865
cordon_bleu_08s.jpg,00051_cordon_bleu,1,0.3498232960700989,cordon_bleu_08s.jpg,00051_cordon_bleu,0.3498232960700989
t-shirt_15s.jpg,00177_t-shirt,1,0.345043808221817,t-shirt_15s.jpg,00177_t-shirt,0.345043808221817
mussel_11s.jpg,00120_mussel,1,0.3413141369819641,mussel_11s.jpg,00120_mussel,0.3413141369819641
highchair_04s.jpg,00095_highchair,1,0.33627915382385254,highchair_04s.jpg,00095_highchair,0.33627915382385254
tongs_12s.jpg,00185_tongs,1,0.33405494689941406,tongs_12s.jpg,00185_tongs,0.33405494689941406
baton4_05s.jpg,00010_baton4,1,0.3323139250278473,baton4_05s.jpg,00010_baton4,0.3323139250278473
wallpaper_01b.jpg,00194_wallpaper,1,0.3280773162841797,wallpaper_01b.jpg,00194_wallpaper,0.3280773162841797
coverall_06s.jpg,00052_coverall,1,0.32717591524124146,coverall_06s.jpg,00052_coverall,0.32717591524124146
tiara_07s.jpg,00182_tiara,1,0.32473117113113403,tiara_07s.jpg,00182_tiara,0.32473117113113403
wok_12s.jpg,00200_wok,1,0.32222187519073486,wok_12s.jpg,00200_wok,0.32222187519073486
station_wagon_04s.jpg,00172_station_wagon,1,0.3166670799255371,station_wagon_04s.jpg,00172_station_wagon,0.3166670799255371
scallion_04s.jpg,00158_scallion,1,0.3156391978263855,scallion_04s.jpg,00158_scallion,0.3156391978263855
television_12s.jpg,00181_television,1,0.30858391523361206,television_12s.jpg,00181_television,0.30858391523361206
bush_07s.jpg,00028_bush,1,0.30627715587615967,bush_07s.jpg,00028_bush,0.30627715587615967
caterpillar_03s.jpg,00034_caterpillar,1,0.30569231510162354,caterpillar_03s.jpg,00034_caterpillar,0.30569231510162354
nightstand_05s.jpg,00121_nightstand,1,0.30453577637672424,nightstand_05s.jpg,00121_nightstand,0.30453577637672424
folder_11s.jpg,00077_folder,1,0.3036448061466217,folder_11s.jpg,00077_folder,0.3036448061466217
```
### `artifacts/test_metrics_signal_averaged.json` (2572 bytes)
```
{
  "run_name": "b32q_linear_head_s42",
  "epoch": 29,
  "n_images": 200,
  "min_repeats": 80,
  "switches": {
    "USE_MVNN": true,
    "TRAIN_AVG_PROB": 0.5,
    "TRAIN_AVG_MAX_K": 4,
    "LABEL_SMOOTHING": 0.1,
    "SPATIAL_DEPTHWISE": true,
    "AUGMENT_EEG": true,
    "LEARNABLE_TEMPERATURE": false
  },
  "all_repeats": {
    "recall@1": 0.25999999046325684,
    "recall@5": 0.5799999833106995,
    "recall@10": 0.75,
    "mrr": 0.4132196307182312,
    "median_rank": 4.0,
    "mean_rank": 9.994999885559082,
    "mean_pair_cosine": 0.26675689220428467,
    "chance_recall@1": 0.005
  },
  "curve": {
    "1": {
      "recall@1": 0.041999999433755875,
      "recall@5": 0.15949999913573265,
      "recall@10": 0.24349999874830247,
      "mrr": 0.11516360342502593,
      "median_rank": 32.4,
      "mean_rank": 49.19549980163574,
      "mean_pair_cosine": 0.11592264473438263,
      "chance_recall@1": 0.004999999999999999
    },
    "2": {
      "recall@1": 0.07500000037252903,
      "recall@5": 0.21400000005960465,
      "recall@10": 0.3280000016093254,
      "mrr": 0.15958943143486976,
      "median_rank": 21.1,
      "mean_rank": 37.56349983215332,
      "mean_pair_cosine": 0.1440140798687935,
      "chance_recall@1": 0.004999999999999999
    },
    "5": {
      "recall@1": 0.13800000101327897,
      "recall@5": 0.34550000429153443,
      "recall@10": 0.4955000013113022,
      "mrr": 0.24909763038158417,
```
### `artifacts_backup_original/test_metrics_signal_averaged.json` (2383 bytes)
```
{
  "run_name": "conformer_20260926_202431",
  "switches": {
    "USE_MVNN": true,
    "TRAIN_AVG_PROB": 0.5,
    "TRAIN_AVG_MAX_K": 4,
    "LABEL_SMOOTHING": 0.1,
    "SPATIAL_DEPTHWISE": true
  },
  "all_repeats": {
    "recall@1": 0.1599999964237213,
    "recall@5": 0.429999977350235,
    "recall@10": 0.5999999642372131,
    "mrr": 0.2978580892086029,
    "median_rank": 6.0,
    "mean_rank": 18.114999771118164,
    "mean_pair_cosine": 0.2644769847393036,
    "chance_recall@1": 0.005
  },
  "curve": {
    "1": {
      "recall@1": 0.03200000002980232,
      "recall@5": 0.14299999475479125,
      "recall@10": 0.24799999594688416,
      "mrr": 0.10408466309309006,
      "median_rank": 34.2,
      "mean_rank": 50.84199829101563,
      "mean_pair_cosine": 0.19385352432727815,
      "chance_recall@1": 0.005
    },
    "2": {
      "recall@1": 0.05399999842047691,
      "recall@5": 0.1689999967813492,
      "recall@10": 0.2759999930858612,
      "mrr": 0.1292777255177498,
      "median_rank": 27.0,
      "mean_rank": 43.204000091552736,
      "mean_pair_cosine": 0.2000389039516449,
      "chance_recall@1": 0.005
    },
    "5": {
      "recall@1": 0.09699999690055847,
      "recall@5": 0.2639999955892563,
      "recall@10": 0.4060000002384186,
      "mrr": 0.19386335611343383,
      "median_rank": 15.4,
      "mean_rank": 30.756998825073243,
      "mean_pair_cosine": 0.2275150567293167,
      "chance_recall@1": 0.005
    },
```
### `artifacts_backup_repro22/test_metrics_signal_averaged.json` (2572 bytes)
```
{
  "run_name": "repro_s42",
  "epoch": 15,
  "n_images": 200,
  "min_repeats": 80,
  "switches": {
    "USE_MVNN": true,
    "TRAIN_AVG_PROB": 0.5,
    "TRAIN_AVG_MAX_K": 4,
    "LABEL_SMOOTHING": 0.1,
    "SPATIAL_DEPTHWISE": true,
    "AUGMENT_EEG": true,
    "LEARNABLE_TEMPERATURE": false
  },
  "all_repeats": {
    "recall@1": 0.2199999988079071,
    "recall@5": 0.46000000834465027,
    "recall@10": 0.5649999976158142,
    "mrr": 0.34097668528556824,
    "median_rank": 7.0,
    "mean_rank": 17.96500015258789,
    "mean_pair_cosine": 0.25904005765914917,
    "chance_recall@1": 0.005
  },
  "curve": {
    "1": {
      "recall@1": 0.036499999929219484,
      "recall@5": 0.1285000003874302,
      "recall@10": 0.2185000002384186,
      "mrr": 0.10108562856912613,
      "median_rank": 36.5,
      "mean_rank": 53.3185001373291,
      "mean_pair_cosine": 0.1424427017569542,
      "chance_recall@1": 0.004999999999999999
    },
    "2": {
      "recall@1": 0.05600000023841858,
      "recall@5": 0.18049999922513962,
      "recall@10": 0.2924999952316284,
      "mrr": 0.13393643572926522,
      "median_rank": 26.2,
      "mean_rank": 42.1004997253418,
      "mean_pair_cosine": 0.16663891226053237,
      "chance_recall@1": 0.004999999999999999
    },
    "5": {
      "recall@1": 0.09949999898672104,
      "recall@5": 0.2844999998807907,
      "recall@10": 0.41250000298023226,
      "mrr": 0.20205684006214142,
```
### `data/test_trial_image_mapping.csv` (4183859 bytes)
```
subject,session,run,task,trial_index,onset,sample_original,sample_250hz,duration,value,trial_type,tot_img_number,img_category,category_name,block,sequence,img_in_sequence,soa,epoch_start,epoch_end,sampling_rate,n_channels,n_samples,test_img_number,image_filename,image_concept,image_path,image_exists
sub-01,ses-01,test,test,0,21.644,21644,5411,0.0999672414036467,154,image,154,154,00154_sailboat,1,1,1,,-0.1,0.8,250,63,225,154,sailboat_05s.jpg,00154_sailboat,C:\things_eeg2\sub-01\stimuli\test_images\00154_sailboat\sailboat_05s.jpg,True
sub-01,ses-01,test,test,1,21.845,21845,5461,0.0999667853511709,196,image,196,196,00196_wheat,1,1,2,0.1999394732456494,-0.1,0.8,250,63,225,196,wheat_05n.jpg,00196_wheat,C:\things_eeg2\sub-01\stimuli\test_images\00196_wheat\wheat_05n.jpg,True
sub-01,ses-01,test,test,2,22.044,22044,5511,0.0999592853513604,84,image,84,84,00084_golf_cart,1,1,3,0.1999433999999382,-0.1,0.8,250,63,225,84,golf_cart_06s.jpg,00084_golf_cart,C:\things_eeg2\sub-01\stimuli\test_images\00084_golf_cart\golf_cart_06s.jpg,True
sub-01,ses-01,test,test,3,22.243,22243,5561,0.0999713853507273,25,image,25,25,00025_buggy,1,1,4,0.1999158681583139,-0.1,0.8,250,63,225,25,buggy_07s.jpg,00025_buggy,C:\things_eeg2\sub-01\stimuli\test_images\00025_buggy\buggy_07s.jpg,True
sub-01,ses-01,test,test,4,22.443,22443,5611,0.0999741999994512,43,image,43,43,00043_cleat,1,1,5,0.1999435318421092,-0.1,0.8,250,63,225,43,cleat_09s.jpg,00043_cleat,C:\things_eeg2\sub-01\stimuli\test_images\00043_cleat\cleat_09s.jpg,True
sub-01,ses-01,test,test,5,22.643,22643,5661,0.0999735853511083,158,image,158,158,00158_scallion,1,1,6,0.1999241681578496,-0.1,0.8,250,63,225,158,scallion_04s.jpg,00158_scallion,C:\things_eeg2\sub-01\stimuli\test_images\00158_scallion\scallion_04s.jpg,True
sub-01,ses-01,test,test,6,22.843,22843,5711,0.0999777999995785,67,image,67,67,00067_drum,1,1,7,0.1999443757895278,-0.1,0.8,250,63,225,67,drum_01b.jpg,00067_drum,C:\things_eeg2\sub-01\stimuli\test_images\00067_drum\drum_01b.jpg,True
sub-01,ses-01,test,test,7,23.043,23043,5761,0.0999834146487046,104,image,104,104,00104_kneepad,1,1,8,0.1999205242100288,-0.1,0.8,250,63,225,104,kneepad_12s.jpg,00104_kneepad,C:\things_eeg2\sub-01\stimuli\test_images\00104_kneepad\kneepad_12s.jpg,True
sub-01,ses-01,test,test,8,23.243,23243,5811,0.0999687853509385,156,image,156,156,00156_sandpaper,1,1,9,0.1999473904388651,-0.1,0.8,250,63,225,156,sandpaper_08s.jpg,00156_sandpaper,C:\things_eeg2\sub-01\stimuli\test_images\00156_sandpaper\sandpaper_08s.jpg,True
sub-01,ses-01,test,test,9,23.443,23443,5861,0.0999750292985481,171,image,171,171,00171_spoon,1,1,10,0.1999204095618552,-0.1,0.8,250,63,225,171,spoon_04s.jpg,00171_spoon,C:\things_eeg2\sub-01\stimuli\test_images\00171_spoon\spoon_04s.jpg,True
sub-01,ses-01,test,test,10,23.643,23643,5911,0.0999690999997255,66,image,66,66,00066_dreidel,1,1,11,0.1999494757892534,-0.1,0.8,250,63,225,66,dreidel_01b.jpg,00066_dreidel,C:\things_eeg2\sub-01\stimuli\test_images\00066_dreidel\dreidel_01b.jpg,True
sub-01,ses-01,test,test,11,23.843,23843,5961,0.0999726000000009,182,image,182,182,00182_tiara,1,1,12,0.1999217388593024,-0.1,0.8,250,63,225,182,tiara_07s.jpg,00182_tiara,C:\things_eeg2\sub-01\stimuli\test_images\00182_tiara\tiara_07s.jpg,True
sub-01,ses-01,test,test,12,24.043,24043,6011,0.0999681000002965,94,image,94,94,00094_headscarf,1,1,13,0.199951261140086,-0.1,0.8,250,63,225,94,headscarf_03s.jpg,00094_headscarf,C:\things_eeg2\sub-01\stimuli\test_images\00094_headscarf\headscarf_03s.jpg,True
sub-01,ses-01,test,test,13,24.242,24242,6060,0.099970199999916,14,image,14,14,00014_bike,1,1,14,0.1999274242107276,-0.1,0.8,250,63,225,14,bike_22s.jpg,00014_bike,C:\things_eeg2\sub-01\stimuli\test_images\00014_bike\bike_22s.jpg,True
sub-01,ses-01,test,test,14,24.442,24442,6110,0.0999629560528774,193,image,193,193,00193_volleyball,1,1,15,0.1999284000003172,-0.1,0.8,250,63,225,193,volleyball_10s.jpg,00193_volleyball,C:\things_eeg2\sub-01\stimuli\test_images\00193_volleyball\volleyball_10s.jpg,True
sub-01,ses-01,test,test,15,24.643,24643,6161,0.0999602292977215,195,image,195,195,00195_walnut,1,1,16,0.199952531841518,-0.1,0.8,250,63,225,195,walnut_02s.jpg,00195_walnut,C:\things_eeg2\sub-01\stimuli\test_images\00195_walnut\walnut_02s.jpg,True
sub-01,ses-01,test,test,16,24.843,24843,6211,0.0999702146500567,98,image,98,98,00098_ice_cube,1,1,17,0.1999254292977639,-0.1,0.8,250,63,225,98,ice_cube_11s.jpg,00098_ice_cube,C:\things_eeg2\sub-01\stimuli\test_images\00098_ice_cube\ice_cube_11s.jpg,True
sub-01,ses-01,test,test,17,25.042,25042,6260,0.0999713999999585,91,image,91,91,00091_hamburger,1,1,18,0.1999167535095694,-0.1,0.8,250,63,225,91,hamburger_01s.jpg,00091_hamburger,C:\things_eeg2\sub-01\stimuli\test_images\00091_hamburger\hamburger_01s.jpg,True
sub-01,ses-01,test,test,18,25.243,25243,6311,0.0999596292986098,107,image,107,107,00107_lampshade,1,1,19,0.1999576464904748,-0.1,0.8,250,63,225,107,lampshade_05s.jpg,00107_lampshade,C:\things_eeg2\sub-01\stimuli\test_images\00107_lampshade\lampshade_05s.jpg,True
sub-01,ses-01,test,test,19,25.442,25442,6360,0.0999795146490214,52,image,52,52,00052_coverall,1,1,20,0.1999141388605494,-0.1,0.8,250,63,225,52,coverall_06s.jpg,00052_coverall,C:\things_eeg2\sub-01\stimuli\test_images\00052_coverall\coverall_06s.jpg,True
sub-01,ses-01,test,test,20,28.308,28308,7077,0.0999817560523297,71,image,71,71,00071_egg,1,2,1,0.0,-0.1,0.8,250,63,225,71,egg_12s.jpg,00071_egg,C:\things_eeg2\sub-01\stimuli\test_images\00071_egg\egg_12s.jpg,True
sub-01,ses-01,test,test,21,28.508,28508,7127,0.099967099999958,80,image,80,80,00080_french_horn,1,2,2,0.199966217192923,-0.1,0.8,250,63,225,80,french_horn_03s.jpg,00080_french_horn,C:\things_eeg2\sub-01\stimuli\test_images\00080_french_horn\french_horn_03s.jpg,True
sub-01,ses-01,test,test,22,28.708,28708,7177,0.0999678146490623,132,image,132,132,00132_pepper1,1,2,3,0.1999135242103875,-0.1,0.8,250,63,225,132,pepper1_14s.jpg,00132_pepper1,C:\things_eeg2\sub-01\stimuli\test_images\00132_pepper1\pepper1_14s.jpg,True
sub-01,ses-01,test,test,23,28.908,28908,7227,0.0999651146485121,195,image,195,195,00195_walnut,1,2,4,0.1999440757899719,-0.1,0.8,250,63,225,195,walnut_02s.jpg,00195_walnut,C:\things_eeg2\sub-01\stimuli\test_images\00195_walnut\walnut_02s.jpg,True
sub-01,ses-01,test,test,24,29.107,29107,7277,0.0999773000003187,49,image,49,49,00049_coffeemaker,1,2,5,0.1999213095614322,-0.1,0.8,250,63,225,49,coffeemaker_13s.jpg,00049_coffeemaker,C:\things_eeg2\sub-01\stimuli\test_images\00049_coffeemaker\coffeemaker_13s.jpg,True
sub-01,ses-01,test,test,25,29.308,29308,7327,0.0999609999998938,75,image,75,75,00075_ferry,1,2,6,0.1999571904379991,-0.1,0.8,250,63,225,75,ferry_06s.jpg,00075_ferry,C:\things_eeg2\sub-01\stimuli\test_images\00075_ferry\ferry_06s.jpg,True
sub-01,ses-01,test,test,26,29.507,29507,7377,0.0999691146489567,20,image,20,20,00020_bottle_opener,1,2,7,0.1999075242110848,-0.1,0.8,250,63,225,20,bottle_opener_13s.jpg,00020_bottle_opener,C:\things_eeg2\sub-01\stimuli\test_images\00020_bottle_opener\bottle_opener_13s.jpg,True
sub-01,ses-01,test,test,27,29.708,29708,7427,0.0999674853510441,45,image,45,45,00045_coat,1,2,8,0.1999462050871443,-0.1,0.8,250,63,225,45,coat_01b.jpg,00045_coat,C:\things_eeg2\sub-01\stimuli\test_images\00045_coat\coat_01b.jpg,True
sub-01,ses-01,test,test,28,29.907,29907,7477,0.0999689292975745,23,image,23,23,00023_breadbox,1,2,9,0.1999312802636268,-0.1,0.8,250,63,225,23,breadbox_01b.jpg,00023_breadbox,C:\things_eeg2\sub-01\stimuli\test_images\00023_breadbox\breadbox_01b.jpg,True
sub-01,ses-01,test,test,29,30.108,30108,7527,0.0999669853508748,121,image,121,121,00121_nightstand,1,2,10,0.1999467050873136,-0.1,0.8,250,63,225,121,nightstand_05s.jpg,00121_nightstand,C:\things_eeg2\sub-01\stimuli\test_images\00121_nightstand\nightstand_05s.jpg,True
sub-01,ses-01,test,test,30,30.307,30307,7577,0.0999766267550512,112,image,112,112,00112_marijuana,1,2,11,0.1999100095617905,-0.1,0.8,250,63,225,112,marijuana_13s.jpg,00112_marijuana,C:\things_eeg2\sub-01\stimuli\test_images\00112_marijuana\marijuana_13s.jpg,True
sub-01,ses-01,test,test,31,30.508,30508,7627,0.0999607000003379,68,image,68,68,00068_duffel_bag,1,2,12,0.1999643757890226,-0.1,0.8,250,63,225,68,duffel_bag_03s.jpg,00068_duffel_bag,C:\things_eeg2\sub-01\stimuli\test_images\00068_duffel_bag\duffel_bag_03s.jpg,True
sub-01,ses-01,test,test,32,30.707,30707,7677,0.0999713999999585,179,image,179,179,00179_taillight,1,2,13,0.1999015388601037,-0.1,0.8,250,63,225,179,taillight_08s.jpg,00179_taillight,C:\things_eeg2\sub-01\stimuli\test_images\00179_taillight\taillight_08s.jpg,True
sub-01,ses-01,test,test,33,30.907,30907,7727,0.0999582732456474,49,image,49,49,00049_coffeemaker,1,2,14,0.1999691878945668,-0.1,0.8,250,63,225,49,coffeemaker_13s.jpg,00049_coffeemaker,C:\things_eeg2\sub-01\stimuli\test_images\00049_coffeemaker\coffeemaker_13s.jpg,True
sub-01,ses-01,test,test,34,31.107,31107,7777,0.0999619292979332,51,image,51,51,00051_cordon_bleu,1,2,15,0.1999091828074597,-0.1,0.8,250,63,225,51,cordon_bleu_08s.jpg,00051_cordon_bleu,C:\things_eeg2\sub-01\stimuli\test_images\00051_cordon_bleu\cordon_bleu_08s.jpg,True
sub-01,ses-01,test,test,35,31.307,31307,7827,0.0999585853505777,103,image,103,103,00103_kettle,1,2,16,0.1999535050872509,-0.1,0.8,250,63,225,103,kettle_03n.jpg,00103_kettle,C:\things_eeg2\sub-01\stimuli\test_images\00103_kettle\kettle_03n.jpg,True
sub-01,ses-01,test,test,36,31.507,31507,7877,0.0999681146495277,190,image,190,190,00190_turkey,1,2,17,0.1999134095613044,-0.1,0.8,250,63,225,190,turkey_01s.jpg,00190_turkey,C:\things_eeg2\sub-01\stimuli\test_images\00190_turkey\turkey_01s.jpg,True
sub-01,ses-01,test,test,37,31.707,31707,7927,0.0999509802632019,167,image,167,167,00167_slide,1,2,18,0.1999573757893813,-0.1,0.8,250,63,225,167,slide_04s.jpg,00167_slide,C:\things_eeg2\sub-01\stimuli\test_images\00167_slide\slide_04s.jpg,True
sub-01,ses-01,test,test,38,31.907,31907,7977,0.0999639000001479,152,image,152,152,00152_rooster,1,2,19,0.1999159388597036,-0.1,0.8,250,63,225,152,rooster_03s.jpg,00152_rooster,C:\things_eeg2\sub-01\stimuli\test_images\00152_rooster\rooster_03s.jpg,True
sub-01,ses-01,test,test,39,32.107,32107,8027,0.0999676000001272,2,image,2,2,00002_antelope,1,2,20,0.1999383757893156,-0.1,0.8,250,63,225,2,antelope_01b.jpg,00002_antelope,C:\things_eeg2\sub-01\stimuli\test_images\00002_antelope\antelope_01b.jpg,True
sub-01,ses-01,test,test,40,35.355,35355,8839,0.099969570702342,127,image,127,127,00127_ostrich,1,3,1,0.0,-0.1,0.8,250,63,225,127,ostrich_03s.jpg,00127_ostrich,C:\things_eeg2\sub-01\stimuli\test_images\00127_ostrich\ostrich_03s.jpg,True
sub-01,ses-01,test,test,41,35.556,35556,8889,0.0999531999996179,97,image,97,97,00097_hummingbird,1,3,2,0.1999663171936845,-0.1,0.8,250,63,225,97,hummingbird_01b.jpg,00097_hummingbird,C:\things_eeg2\sub-01\stimuli\test_images\00097_hummingbird\hummingbird_01b.jpg,True
sub-01,ses-01,test,test,42,35.755,35755,8939,0.0999680292970879,172,image,172,172,00172_station_wagon,1,3,3,0.199900109561895,-0.1,0.8,250,63,225,172,station_wagon_04s.jpg,00172_station_wagon,C:\things_eeg2\sub-01\stimuli\test_images\00172_station_wagon\station_wagon_04s.jpg,True
sub-01,ses-01,test,test,43,35.956,35956,8989,0.0999768000001495,166,image,166,166,00166_sleeping_bag,1,3,4,0.1999496050866582,-0.1,0.8,250,63,225,166,sleeping_bag_01b.jpg,00166_sleeping_bag,C:\things_eeg2\sub-01\stimuli\test_images\00166_sleeping_bag\sleeping_bag_01b.jpg,True
sub-01,ses-01,test,test,44,36.155,36155,9039,0.0999612292971505,16,image,16,16,00016_blowtorch,1,3,5,0.1999269802645358,-0.1,0.8,250,63,225,16,blowtorch_08s.jpg,00016_blowtorch,C:\things_eeg2\sub-01\stimuli\test_images\00016_blowtorch\blowtorch_08s.jpg,True
sub-01,ses-01,test,test,45,36.356,36356,9089,0.0999520121067689,141,image,141,141,00141_popsicle,1,3,6,0.1999481904367712,-0.1,0.8,250,63,225,141,popsicle_04s.jpg,00141_popsicle,C:\things_eeg2\sub-01\stimuli\test_images\00141_popsicle\popsicle_04s.jpg,True
sub-01,ses-01,test,test,46,36.555,36555,9139,0.0999659585968402,24,image,24,24,00024_bug,1,3,7,0.1999150095625737,-0.1,0.8,250,63,225,24,bug_08s.jpg,00024_bug,C:\things_eeg2\sub-01\stimuli\test_images\00024_bug\bug_08s.jpg,True
sub-01,ses-01,test,test,47,36.756,36756,9189,0.0999466681578269,109,image,109,109,00109_lettuce,1,3,8,0.199953405087399,-0.1,0.8,250,63,225,109,lettuce_05n.jpg,00109_lettuce,C:\things_eeg2\sub-01\stimuli\test_images\00109_lettuce\lettuce_05n.jpg,True
sub-01,ses-01,test,test,48,36.955,36955,9239,0.0999647292983354,144,image,144,144,00144_pug,1,3,9,0.1999201095613898,-0.1,0.8,250,63,225,144,pug_09s.jpg,00144_pug,C:\things_eeg2\sub-01\stimuli\test_images\00144_pug\pug_09s.jpg,True
```

## 6. Python Scripts
- `app.py` (716 lines)
- `scripts/build_epochs.py` (167 lines)
- `scripts/cache_features.py` (78 lines)
- `scripts/check_dataset.py` (224 lines)
- `scripts/diagnose_training.py` (148 lines)
- `scripts/evaluate.py` (80 lines)
- `scripts/export_app_artifacts.py` (151 lines)
- `scripts/export_benchmark_lite.py` (75 lines)
- `scripts/inspect_dataset.py` (170 lines)
- `scripts/make_kaggle_upload.py` (102 lines)
- `scripts/run_ablation.py` (40 lines)
- `src/__init__.py` (1 lines)
- `src/data/__init__.py` (25 lines)
- `src/data/channels.py` (19 lines)
- `src/data/eeg_dataset.py` (181 lines)
- `src/data/epoch_view.py` (130 lines)
- `src/data/event_parser.py` (297 lines)
- `src/data/mvnn.py` (164 lines)
- `src/data/preprocessing.py` (221 lines)
- `src/data/synthetic.py` (94 lines)
- `src/evaluation/__init__.py` (16 lines)
- `src/evaluation/faiss_index.py` (55 lines)
- `src/evaluation/metrics.py` (45 lines)
- `src/evaluation/retrieval.py` (80 lines)
- `src/evaluation/signal_averaged.py` (84 lines)
- `src/inference/__init__.py` (1 lines)
- `src/inference/eeg_input.py` (95 lines)
- `src/inference/insights.py` (102 lines)
- `src/inference/pipeline.py` (114 lines)
- `src/models/__init__.py` (36 lines)
- `src/models/aligner.py` (82 lines)
- `src/models/eeg_conformer.py` (96 lines)
- `src/models/eeg_encoder.py` (82 lines)
- `src/models/eegnet_encoder.py` (157 lines)
- `src/models/projection_head.py` (37 lines)
- `src/models/spatial_gnn.py` (226 lines)
- `src/models/subject_adversary.py` (79 lines)
- `src/training/__init__.py` (1 lines)
- `src/training/ablation.py` (252 lines)
- `src/training/losses.py` (102 lines)
- `src/training/train_alignment.py` (544 lines)
- `src/utils/__init__.py` (14 lines)
- `src/utils/config.py` (49 lines)
- `src/utils/logging.py` (19 lines)
- `src/utils/seed.py` (20 lines)
- `src/vision/__init__.py` (25 lines)
- `src/vision/cache_embeddings.py` (204 lines)
- `src/vision/clip_features.py` (60 lines)
- `src/vision/dinov2_features.py` (64 lines)
- `src/vision/image_projection.py` (52 lines)
- `tests/test_ablation.py` (127 lines)
- `tests/test_alignment_training.py` (155 lines)
- `tests/test_eeg_preprocessing.py` (91 lines)
- `tests/test_eeg_upload.py` (73 lines)
- `tests/test_epoch_view.py` (87 lines)
- `tests/test_insights.py` (43 lines)
- `tests/test_losses_metrics.py` (166 lines)
- `tests/test_models.py` (191 lines)
- `tests/test_mvnn.py` (100 lines)
- `tests/test_pairing.py` (80 lines)
- `tests/test_preprocessing_synthetic.py` (163 lines)
- `tests/test_real_data_path_integration.py` (150 lines)
- `tests/test_real_layouts.py` (112 lines)
- `tests/test_step0_recipe.py` (172 lines)
- `tests/test_step1_views.py` (72 lines)
- `tests/test_step2_vision.py` (80 lines)
- `tests/test_step3_regularization.py` (59 lines)
- `tests/test_stimuli_and_cache.py` (106 lines)
- `tests/test_vision_pipeline.py` (91 lines)

## 7. Dataset, Manifest & Cache Files
```
artifacts/gallery_features.npz (736744 bytes)
artifacts/mvnn_whitening.npz (64474 bytes)
data/benchmark_lite.npz (56761454 bytes)
data/sample_eeg.npy (56828 bytes)
data/sample_sailboat_avg.npy (56828 bytes)
data/test_eeg.npy (919900928 bytes)
scripts/cache_features.py (3679 bytes)
src/vision/cache_embeddings.py (7840 bytes)
tests/test_stimuli_and_cache.py (5508 bytes)
```

## 8. Deployment & Release Files
```
.dockerignore
Dockerfile
requirements.txt
```

## 9. Environment
- **Python:** `3.12.3`
- **PyTorch:** `2.15.0+cpu` | **CUDA:** `False`
