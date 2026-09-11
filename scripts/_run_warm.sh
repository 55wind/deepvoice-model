#!/usr/bin/env bash
cd /d/ORCA/Deepvoice_Model || exit 1
exec bash scripts/warm_cache_v2.sh > logs_warmcache.log 2> logs_warmcache.err
