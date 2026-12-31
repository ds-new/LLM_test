#!/bin/bash
# connectivity probe only: no login, no key
for u in https://api.wandb.ai https://api.wandb.ai/healthz https://wandb.ai; do
  echo "$u -> $(curl -sS -m 10 -o /tmp/r2_body.txt -w '%{http_code}' $u 2>&1) body: $(head -c 160 /tmp/r2_body.txt | tr '\n' ' ')"
done
