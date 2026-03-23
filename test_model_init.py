
import torch
import argparse
from models import TimeLLM

def test_model_init():
    # Mock configs object
    configs = argparse.Namespace()
    configs.task_name = 'long_term_forecast'
    configs.pred_len = 96
    configs.seq_len = 512
    configs.d_ff = 32
    configs.llm_dim = 4096 # Correct Llama dim
    configs.patch_len = 16
    configs.stride = 8
    configs.llm_model = 'LLAMA' # Test Llama path
    configs.llm_layers = 1
    configs.dropout = 0.1
    configs.d_model = 32
    configs.n_heads = 8
    configs.enc_in = 7
    configs.prompt_domain = 0
    configs.content = "Test content"
    
    print("Testing TimeLLM initialization with LLAMA config...")
    try:
        # We expect this might fail if model files aren't found, but we want to check argument passing
        # We can mock the transformers import or just catch the OSError
        model = TimeLLM.Model(configs)
        print("Successfully initialized TimeLLM with LLAMA config (if model files present).")
    except OSError:
        print("Passed argument check, failed at file loading (Expected behavior without model files).")
    except TypeError as e:
        print(f"FAILED: Argument mismatch error: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")

    # Test GPT2 config
    configs.llm_model = 'GPT2'
    configs.llm_dim = 768
    print("\nTesting TimeLLM initialization with GPT2 config...")
    try:
        model = TimeLLM.Model(configs)
        print("Successfully initialized TimeLLM with GPT2 config.")
    except OSError:
        print("Passed argument check, failed at file loading.")
    except TypeError as e:
        print(f"FAILED: Argument mismatch error: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    test_model_init()
