#!/bin/bash -e
python main.py --model tfdn --en tfdn --config super_resolution.yaml --learning_rate 0.001 \
            --srb 5 --mask --test_model CRNN --finetune --gradient --vgg