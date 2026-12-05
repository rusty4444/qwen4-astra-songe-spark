# SPDX-License-Identifier: Apache-2.0
import os,traceback
try:
 from qwen4_lora_geometry import install
 install()
except BaseException:
 traceback.print_exc()
 os._exit(86)