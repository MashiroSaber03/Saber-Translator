"""Repair choices shared by document validation and inference."""

LAMA_METHODS = ("lama_mpe", "litelama", "lama_manga")
INPAINT_MODELS = frozenset((*LAMA_METHODS, "flux3"))
INPAINT_METHODS = frozenset({"solid", *INPAINT_MODELS})
