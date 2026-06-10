import os
import argparse
import json
import torch
import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from train_lstm import LSTMSentimentClassifier

def export_lstm(model_dir, output_dir):
    """
    Exports trained PyTorch LSTM model to TorchScript and ONNX.
    """
    model_path = os.path.join(model_dir, "lstm_model.pt")
    if not os.path.exists(model_path):
        print("LSTM model checkpoint not found. Skipping LSTM export.")
        return
        
    print("Loading LSTM model for export...")
    checkpoint = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False)
    hp = checkpoint['hyperparameters']
    
    model = LSTMSentimentClassifier(
        vocab_size=hp['vocab_size'],
        embedding_dim=hp['embedding_dim'],
        hidden_dim=hp['hidden_dim'],
        num_classes=hp['num_classes'],
        num_layers=hp['num_layers'],
        dropout=hp['dropout']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 1. Export to TorchScript via Tracing
    print("Tracing LSTM model to TorchScript...")
    dummy_input = torch.zeros((1, 128), dtype=torch.long)
    try:
        traced_model = torch.jit.trace(model, dummy_input)
        ts_path = os.path.join(output_dir, "model.pt")
        traced_model.save(ts_path)
        print(f"LSTM TorchScript model saved to {ts_path}")
    except Exception as e:
        print(f"Error tracing LSTM model to TorchScript: {e}")
        
    # 2. Export to ONNX
    print("Exporting LSTM model to ONNX...")
    onnx_path = os.path.join(output_dir, "model.onnx")
    try:
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size', 1: 'sequence_length'},
                'output': {0: 'batch_size'}
            },
            opset_version=12
        )
        print(f"LSTM ONNX model saved to {onnx_path}")
        
        # Verify ONNX
        verify_onnx(model, onnx_path, dummy_input)
    except Exception as e:
        print(f"Error exporting LSTM model to ONNX: {e}")

def export_transformer(model_type, model_dir, output_dir):
    """
    Exports trained BERT/DistilBERT model to TorchScript and ONNX.
    """
    model_save_dir = os.path.join(model_dir, f"{model_type}_model_best")
    if not os.path.exists(model_save_dir):
        print(f"Finetuned {model_type} model folder not found at {model_save_dir}. Skipping.")
        return
        
    print(f"Loading {model_type} model and tokenizer for export...")
    tokenizer = AutoTokenizer.from_pretrained(model_save_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_save_dir)
    model.eval()
    
    # Create dummy text inputs
    text = "This is a sample sentence for verifying model export outputs."
    inputs = tokenizer(text, padding="max_length", max_length=128, return_tensors="pt")
    
    # Extract keys and convert to tuple of inputs for PyTorch tracer
    input_ids = inputs['input_ids']
    attention_mask = inputs['attention_mask']
    
    # 1. Export to TorchScript via Tracing
    print(f"Tracing {model_type} model to TorchScript...")
    ts_path = os.path.join(output_dir, f"{model_type}_model.pt")
    try:
        # We need to trace with a tuple of inputs
        if 'token_type_ids' in inputs:
            token_type_ids = inputs['token_type_ids']
            traced_model = torch.jit.trace(model, (input_ids, attention_mask, token_type_ids), strict=False)
        else:
            traced_model = torch.jit.trace(model, (input_ids, attention_mask), strict=False)
            
        traced_model.save(ts_path)
        print(f"{model_type} TorchScript model saved to {ts_path}")
    except Exception as e:
        print(f"Error tracing {model_type} model to TorchScript: {e}")
        
    # 2. Export to ONNX
    print(f"Exporting {model_type} model to ONNX...")
    onnx_path = os.path.join(output_dir, f"{model_type}_model.onnx")
    
    input_names = ['input_ids', 'attention_mask']
    dynamic_axes = {
        'input_ids': {0: 'batch_size', 1: 'sequence_length'},
        'attention_mask': {0: 'batch_size', 1: 'sequence_length'},
        'logits': {0: 'batch_size'}
    }
    
    model_inputs = (input_ids, attention_mask)
    
    if 'token_type_ids' in inputs:
        input_names.append('token_type_ids')
        dynamic_axes['token_type_ids'] = {0: 'batch_size', 1: 'sequence_length'}
        model_inputs = (input_ids, attention_mask, inputs['token_type_ids'])
        
    try:
        torch.onnx.export(
            model,
            model_inputs,
            onnx_path,
            input_names=input_names,
            output_names=['logits'],
            dynamic_axes=dynamic_axes,
            opset_version=12
        )
        print(f"{model_type} ONNX model saved to {onnx_path}")
        
        # Verify ONNX
        verify_onnx_transformer(model, onnx_path, model_inputs, input_names)
    except Exception as e:
        print(f"Error exporting {model_type} model to ONNX: {e}")

def verify_onnx(pytorch_model, onnx_path, dummy_input):
    """
    Verifies that ONNX outputs match PyTorch outputs.
    """
    try:
        import onnxruntime as ort
        print("Verifying ONNX model outputs...")
        
        # PyTorch prediction
        with torch.no_grad():
            py_output = pytorch_model(dummy_input).numpy()
            
        # ONNX Runtime prediction
        ort_session = ort.InferenceSession(onnx_path)
        ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}
        ort_output = ort_session.run(None, ort_inputs)[0]
        
        # Compare
        difference = np.max(np.abs(py_output - ort_output))
        print(f"Maximum discrepancy between PyTorch and ONNX outputs: {difference:.2e}")
        if difference < 1e-4:
            print("ONNX model verification succeeded!")
        else:
            print("ONNX model verification warning: output discrepancy is high.")
    except ImportError:
        print("onnxruntime is not installed. Skipping direct output validation.")
    except Exception as e:
        print(f"Error during ONNX verification: {e}")

def verify_onnx_transformer(pytorch_model, onnx_path, dummy_inputs, input_names):
    """
    Verifies that ONNX outputs match PyTorch outputs for Transformers.
    """
    try:
        import onnxruntime as ort
        print("Verifying transformer ONNX outputs...")
        
        # PyTorch prediction
        with torch.no_grad():
            py_output = pytorch_model(*dummy_inputs).logits.numpy()
            
        # ONNX Runtime prediction
        ort_session = ort.InferenceSession(onnx_path)
        
        ort_inputs = {}
        for name, inp in zip(input_names, dummy_inputs):
            ort_inputs[name] = inp.numpy()
            
        ort_output = ort_session.run(None, ort_inputs)[0]
        
        # Compare
        difference = np.max(np.abs(py_output - ort_output))
        print(f"Maximum discrepancy between PyTorch and ONNX outputs: {difference:.2e}")
        if difference < 1e-4:
            print("Transformer ONNX model verification succeeded!")
        else:
            print("Transformer ONNX model verification warning: output discrepancy is high.")
    except ImportError:
        print("onnxruntime is not installed. Skipping direct output validation.")
    except Exception as e:
        print(f"Error during Transformer ONNX verification: {e}")

def main():
    parser = argparse.ArgumentParser(description="Export Trained Models to TorchScript and ONNX")
    parser.add_argument("--model", type=str, default="all", choices=["lstm", "bert", "distilbert", "all"], help="Model to export")
    parser.add_argument("--model_dir", type=str, default="models", help="Directory where models are saved")
    parser.add_argument("--output_dir", type=str, default="models", help="Directory to save exported models")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.model == "lstm" or args.model == "all":
        export_lstm(args.model_dir, args.output_dir)
        
    if args.model == "distilbert" or args.model == "all":
        export_transformer("distilbert", args.model_dir, args.output_dir)
        
    if args.model == "bert" or args.model == "all":
        export_transformer("bert", args.model_dir, args.output_dir)

if __name__ == "__main__":
    main()
