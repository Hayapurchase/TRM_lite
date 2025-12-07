"""FastAPI server for TRM engine."""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import uvicorn

from ..core.engine import TRMEngine
from ..core.models import ReasoningState
from ..training.finetune import FineTuner
from ..training.export_gguf import GGUFExporter


def create_app() -> FastAPI:
    """Create and configure FastAPI app."""
    app = FastAPI(
        title="TRM Recursive Reasoning Engine API",
        description="API for TRM-style recursive reasoning using Ollama",
        version="0.1.0"
    )
    
    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    return app


app = create_app()

# Global engine instance (can be configured per request)
default_engine = TRMEngine()


# Request/Response models
class SolveRequest(BaseModel):
    question: str = Field(..., description="Question or problem to solve")
    model: Optional[str] = Field(default="tinyllama:latest", description="Ollama model name")
    max_iterations: Optional[int] = Field(default=4, description="Maximum recursion iterations")
    temperature: Optional[float] = Field(default=0.7, description="Sampling temperature")


class RecursiveRequest(BaseModel):
    question: str = Field(..., description="Question or problem to solve")
    model: Optional[str] = Field(default="tinyllama:latest", description="Ollama model name")
    max_iterations: Optional[int] = Field(default=4, description="Maximum recursion iterations")
    temperature: Optional[float] = Field(default=0.7, description="Sampling temperature")


class ConsistencyRequest(BaseModel):
    question: str = Field(..., description="Question or problem to solve")
    num_votes: int = Field(default=5, description="Number of parallel reasoning runs")
    model: Optional[str] = Field(default="tinyllama:latest", description="Ollama model name")
    max_iterations: Optional[int] = Field(default=4, description="Maximum recursion iterations")
    temperature: Optional[float] = Field(default=0.7, description="Sampling temperature")


class TrainRequest(BaseModel):
    dataset_path: str = Field(..., description="Path to training dataset")
    base_model: Optional[str] = Field(default="TinyLlama/TinyLlama-1.1B-Chat-v1.0", description="Base model name")
    num_epochs: Optional[int] = Field(default=3, description="Number of training epochs")
    batch_size: Optional[int] = Field(default=4, description="Training batch size")
    learning_rate: Optional[float] = Field(default=2e-4, description="Learning rate")
    use_lora: Optional[bool] = Field(default=True, description="Use LoRA for training")


class ExportRequest(BaseModel):
    model_path: str = Field(..., description="Path to HuggingFace model")
    lora_path: Optional[str] = Field(default=None, description="Path to LoRA adapter (optional)")
    output_name: Optional[str] = Field(default="tinyllama-trm.gguf", description="Output GGUF filename")
    outtype: Optional[str] = Field(default="f16", description="Quantization type")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "TRM Recursive Reasoning Engine API",
        "version": "0.1.0",
        "endpoints": [
            "/solve",
            "/recursive",
            "/consistency",
            "/train",
            "/export-gguf"
        ]
    }


@app.post("/solve")
async def solve(request: SolveRequest) -> Dict[str, Any]:
    """
    Solve a problem using TRM recursive reasoning.
    
    Returns the final reasoning state with solution.
    """
    try:
        engine = TRMEngine(
            model=request.model,
            temperature=request.temperature,
            max_iterations=request.max_iterations
        )
        
        state = engine.solve(
            request.question,
            max_iterations=request.max_iterations
        )
        
        return {
            "question": state.question,
            "solution": state.current_solution.content,
            "iteration": state.iteration,
            "converged": state.converged,
            "history": [
                {
                    "iteration": sol.iteration,
                    "content": sol.content[:200] + "..." if len(sol.content) > 200 else sol.content
                }
                for sol in state.history
            ],
            "reflections_count": len(state.reflections),
            "critiques_count": len(state.critiques)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/recursive")
async def recursive(request: RecursiveRequest) -> Dict[str, Any]:
    """
    Solve with recursive improvement loop.
    
    Same as /solve but with explicit recursive flag.
    """
    return await solve(SolveRequest(**request.dict()))


@app.post("/consistency")
async def consistency(request: ConsistencyRequest) -> Dict[str, Any]:
    """
    Solve with self-consistency voting across multiple runs.
    """
    try:
        engine = TRMEngine(
            model=request.model,
            temperature=request.temperature,
            max_iterations=request.max_iterations
        )
        
        state = engine.solve_with_consistency(
            request.question,
            num_votes=request.num_votes,
            max_iterations=request.max_iterations
        )
        
        return {
            "question": state.question,
            "solution": state.current_solution.content,
            "iteration": state.iteration,
            "converged": state.converged,
            "num_votes": request.num_votes,
            "voted": state.current_solution.metadata.get("voted", False)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/train")
async def train(request: TrainRequest) -> Dict[str, Any]:
    """
    Fine-tune the model on a dataset.
    """
    try:
        tuner = FineTuner(
            base_model=request.base_model,
            use_lora=request.use_lora
        )
        
        config = tuner.train(
            request.dataset_path,
            num_epochs=request.num_epochs,
            batch_size=request.batch_size,
            learning_rate=request.learning_rate
        )
        
        return {
            "status": "training_initiated",
            "config": config,
            "message": "Training configuration saved. Use LitGPT CLI to start training."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/export-gguf")
async def export_gguf(request: ExportRequest) -> Dict[str, Any]:
    """
    Export model to GGUF format.
    """
    try:
        exporter = GGUFExporter()
        
        if request.lora_path:
            output_path = exporter.export_with_lora(
                request.model_path,
                request.lora_path,
                request.output_name
            )
        else:
            output_path = exporter.export(
                request.model_path,
                request.output_name,
                outtype=request.outtype
            )
        
        return {
            "status": "success",
            "output_path": output_path,
            "message": f"Model exported to {output_path}"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

