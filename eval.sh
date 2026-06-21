#!/bin/bash -e
python main.py --model tfdn --en tfdn --config super_resolution.yaml \
            --srb 5 --mask --test_model CRNN --test