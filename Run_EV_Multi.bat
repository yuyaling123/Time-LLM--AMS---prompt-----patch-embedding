@echo off
set PYTHONIOENCODING=utf-8
set PYTHONPATH=%PYTHONPATH%;.

:: ================= CONFIGURATION =================
:: Input Variables: 50 Stations + 7 Weather/Price = 57
set INPUT_VARS=86
:: =================================================

echo ========================================================
echo Starting Time-LLM for EV Load Forecasting (79 Stations)
echo --------------------------------------------------------
echo Mode: Multivariable-to-Multivariable (M)
echo Input Features (enc_in): %INPUT_VARS%
echo Output Features (c_out): %INPUT_VARS%
echo Split: 70%% Train : 20%% Val : 10%% Test
echo ========================================================

:: IMPORTANT: batch_size=1 to prevent CUDA OOM on 8GB VRAM
:: (95 variables * 1 batch = 95 parallel sequences)

D:\Anaconda3\envs\timellm\python.exe run_main.py ^
  --task_name long_term_forecast ^
  --is_training 1 ^
  --root_path ./dataset/EV_Data/ ^
  --data_path EV_Load_Cleaned.csv ^
  --model_id EV_Test_Run ^
  --model TimeLLM ^
  --data EV_Data ^
  --features M ^
  --seq_len 96 ^
  --label_len 24 ^
  --pred_len 24 ^
  --e_layers 2 ^
  --d_layers 1 ^
  --factor 3 ^
  --enc_in %INPUT_VARS% ^
  --dec_in %INPUT_VARS% ^
  --c_out %INPUT_VARS% ^
  --target Station_10 ^
  --batch_size 1 ^
  --learning_rate 0.001 ^
  --llm_layers 6 ^
  --train_epochs 3 ^
  --patience 3 ^
  --llm_model GPT2 ^
  --llm_dim 768 ^
  --num_workers 0 ^
  --model_comment "Full_Stations_721_Split" ^
  --interactive

echo.
echo ========================================================
echo Training Finished!
echo Extracting results for individual stations...
echo ========================================================

:: Run the export script
D:\Anaconda3\envs\timellm\python.exe utils\export_results.py

pause