# SPDX-License-Identifier: Apache-2.0
"""Exact native-token prefix masking; no approximate delimiter matching."""
def assistant_labels(input_ids,prompt_ids):
 if not input_ids or not prompt_ids or len(prompt_ids)>=len(input_ids):
  raise ValueError('Missing assistant target or prompt')
 if input_ids[:len(prompt_ids)]!=prompt_ids:
  raise ValueError('Native training/generation prefix mismatch')
 return [-100]*len(prompt_ids)+list(input_ids[len(prompt_ids):])