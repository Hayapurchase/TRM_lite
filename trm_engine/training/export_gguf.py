"""GGUF export pipeline using llama.cpp."""

import os
import subprocess
import shutil
from pathlib import Path
from typing import Optional
import argparse
import torch


class GGUFExporter:
    """Export models to GGUF format using llama.cpp."""
    
    def __init__(
        self,
        llama_cpp_path: Optional[str] = None,
        output_dir: str = "./output"
    ):
        """
        Initialize GGUF exporter.
        
        Args:
            llama_cpp_path: Path to llama.cpp directory (if not in PATH)
            output_dir: Directory for output files
        """
        self.llama_cpp_path = llama_cpp_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def find_convert_script(self) -> Path:
        """Find llama.cpp convert.py script."""
        if self.llama_cpp_path:
            convert_path = Path(self.llama_cpp_path) / "convert.py"
            if convert_path.exists():
                return convert_path
        
        # Try to find in PATH
        convert_script = shutil.which("convert.py")
        if convert_script:
            return Path(convert_script)
        
        # Try common locations
        common_paths = [
            Path.home() / "llama.cpp" / "convert.py",
            Path("/usr/local/bin/convert.py"),
            Path("./llama.cpp/convert.py")
        ]
        
        for path in common_paths:
            if path.exists():
                return path
        
        raise FileNotFoundError(
            "Could not find llama.cpp convert.py script. "
            "Please install llama.cpp or provide the path with --llama-cpp-path"
        )
    
    def export(
        self,
        model_path: str,
        output_name: str = "tinyllama-trm.gguf",
        model_type: str = "llama",
        outtype: str = "f16"
    ) -> str:
        """
        Export HuggingFace model to GGUF format.
        
        Args:
            model_path: Path to HuggingFace model directory
            output_name: Name of output GGUF file
            model_type: Model type for conversion (llama, mistral, etc.)
            outtype: Output quantization type (f16, q4_0, q4_1, q5_0, q5_1, q8_0)
            
        Returns:
            Path to exported GGUF file
        """
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model path does not exist: {model_path}")
        
        output_path = self.output_dir / output_name
        
        # Find convert script
        convert_script = self.find_convert_script()
        
        # Build conversion command
        cmd = [
            "python",
            str(convert_script),
            "--outfile", str(output_path),
            "--outtype", outtype,
            model_type,
            str(model_path)
        ]
        
        print(f"Converting model to GGUF format...")
        print(f"  Model: {model_path}")
        print(f"  Output: {output_path}")
        print(f"  Type: {model_type}")
        print(f"  Quantization: {outtype}")
        print(f"\nRunning: {' '.join(cmd)}\n")
        
        try:
            result = subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True
            )
            print(result.stdout)
            if result.stderr:
                print("Warnings:", result.stderr)
            
            if output_path.exists():
                print(f"\n✓ Successfully exported to: {output_path}")
                return str(output_path)
            else:
                raise RuntimeError("Export completed but output file not found")
        
        except subprocess.CalledProcessError as e:
            print(f"Error during conversion:")
            print(e.stdout)
            print(e.stderr)
            raise RuntimeError(f"GGUF conversion failed: {e}")
    
    def export_with_lora(
        self,
        base_model_path: str,
        lora_path: str,
        output_name: str = "tinyllama-trm.gguf",
        model_type: str = "llama",
        outtype: str = "f16"
    ) -> str:
        """
        Export model with merged LoRA weights to GGUF.
        
        Args:
            base_model_path: Path to base HuggingFace model
            lora_path: Path to LoRA adapter
            output_name: Name of output GGUF file
            model_type: Model type for conversion
            outtype: Output quantization type
            
        Returns:
            Path to exported GGUF file
        """
        from .lora import LoRAManager
        from transformers import AutoModelForCausalLM
        
        print("Loading base model...")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        print("Merging LoRA weights...")
        lora_manager = LoRAManager(base_model_path)
        merged_model = lora_manager.merge_lora_weights(
            base_model,
            lora_path,
            output_path=None  # Merge in memory
        )
        
        # Save merged model temporarily
        temp_path = self.output_dir / "merged_temp"
        temp_path.mkdir(exist_ok=True)
        merged_model.save_pretrained(str(temp_path))
        
        # Export to GGUF
        try:
            output_path = self.export(
                str(temp_path),
                output_name,
                model_type,
                outtype
            )
        finally:
            # Cleanup temp directory
            if temp_path.exists():
                shutil.rmtree(temp_path)
        
        return output_path


def main():
    """CLI entry point for GGUF export."""
    parser = argparse.ArgumentParser(description="Export model to GGUF format")
    parser.add_argument("--base", required=True, help="Path to base HuggingFace model")
    parser.add_argument("--lora", help="Path to LoRA adapter (optional)")
    parser.add_argument("--out", default="./output/tinyllama-trm.gguf", help="Output GGUF file path")
    parser.add_argument("--llama-cpp-path", help="Path to llama.cpp directory")
    parser.add_argument("--model-type", default="llama", help="Model type (llama, mistral, etc.)")
    parser.add_argument("--outtype", default="f16", help="Quantization type (f16, q4_0, q4_1, etc.)")
    
    args = parser.parse_args()
    
    exporter = GGUFExporter(llama_cpp_path=args.llama_cpp_path)
    
    if args.lora:
        output_path = exporter.export_with_lora(
            args.base,
            args.lora,
            Path(args.out).name,
            args.model_type,
            args.outtype
        )
    else:
        output_path = exporter.export(
            args.base,
            Path(args.out).name,
            args.model_type,
            args.outtype
        )
    
    print(f"\nExport complete: {output_path}")


if __name__ == "__main__":
    main()

