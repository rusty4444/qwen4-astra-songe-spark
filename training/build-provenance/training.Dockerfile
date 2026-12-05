# Recovered historical build input; NOT a newly tested portable build.
FROM lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd
COPY drafter-work/refs/SpecForge /opt/SpecForge
# Qwen4 config requires transformers 5.26; SpecForge's 5.19 pin is too old.
# Install code without letting its old pin replace the Qwen4-capable tokenizer.
RUN pip install --no-deps /opt/SpecForge /opt/SpecForge/plugins/sglang-spec-capture && \
    pip install 'transformers==5.26.0' datasets accelerate openai-harmony tensorboard wandb yunchang 'liger-kernel>=0.8.3,<0.9' && \
    python3 -c "import specforge, transformers; import sglang.srt.model_executor.forward_observer; from sglang.srt.managers.deferred_output import ResponseCompletion; print('CAPTURE_IMPORTS_OK', transformers.__version__)"
WORKDIR /work