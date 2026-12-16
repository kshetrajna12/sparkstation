
# Candidate only. Keep existing pool size and memory guards. Restrict idle
# snapshots and reserve more decode time when another stream is reading input.
ENV TF_DSV41_SESSION_SLOTS=1 TF_DSV41_SESSION_RESIDENT=8 \
    TF_DSV41_SESSION_STAGING_MIB=64 TF_DSV41_PREFILL_SHARE=0.33
