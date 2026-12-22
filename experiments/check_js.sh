#!/bin/bash
# Syntax check for every module of the page
cd "$(dirname "$0")/../site/js"; for f in *.js; do node --input-type=module --check < $f || echo "BAD $f"; done; echo "js ok"
