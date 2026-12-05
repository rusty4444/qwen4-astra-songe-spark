# Recovered historical build input; NOT a newly tested portable build.
FROM qwen4-dspine-training:before-qwen4-template
COPY qwen4-template-addon.py /opt/qwen4-template-addon.py
RUN python3 -c "import pathlib; import specforge.data.template as t; p=pathlib.Path(t.__file__); p.write_text(p.read_text()+pathlib.Path('/opt/qwen4-template-addon.py').read_text())" && python3 -c "from specforge.data.template import TEMPLATE_REGISTRY; assert TEMPLATE_REGISTRY.get('qwen4-off').enable_thinking is False; print('QWEN4_TEMPLATE_REGISTERED')"