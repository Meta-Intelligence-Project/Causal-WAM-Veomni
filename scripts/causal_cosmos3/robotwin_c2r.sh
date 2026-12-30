#!/usr/bin/env bash
# Launch each stage separately in its own environment. See docs/usage/causal_cosmos3_training.md.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
scripts=scripts/causal_cosmos3
export DATA_CONFIG="${DATA_CONFIG:-configs/data/posttraining/robotwin_absolute_joint.yaml}"

case "${1:-}" in
    train)
        : "${MODEL_PATH:?Set MODEL_PATH to the initial WAM directory with transformer/, vae/ and text_tokenizer/}"
        export TRAIN_CONFIG="${TRAIN_CONFIG:-configs/dit/posttraining/causal_cosmos3_edge_action_frame.yaml}"
        export OUTPUT_DIR="${OUTPUT_DIR:-outputs/posttraining/robotwin_c2r_absolute_joint}"
        export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
        exec bash "$scripts/training_scripts/train_action.sh" "${@:2}"
        ;;
    server)
        : "${CHECKPOINT_PATH:?Set CHECKPOINT_PATH to the post-training HF checkpoint}"
        exec bash "$scripts/server_scripts/server.sh" --task policy --source-config "$DATA_CONFIG" "${@:2}"
        ;;
    eval)
        # The simulator host does not need access to the training manifest.
        tasks=(
            adjust_bottle beat_block_hammer blocks_ranking_rgb blocks_ranking_size click_alarmclock
            click_bell dump_bin_bigbin grab_roller handover_block handover_mic hanging_mug lift_pot
            move_can_pot move_pillbottle_pad move_playingcard_away move_stapler_pad open_laptop
            open_microwave pick_diverse_bottles pick_dual_bottles place_a2b_left place_a2b_right
            place_bread_basket place_bread_skillet place_burger_fries place_can_basket place_cans_plasticbox
            place_container_plate place_dual_shoes place_empty_cup place_fan place_mouse_pad place_object_basket
            place_object_scale place_object_stand place_phone_stand place_shoe press_stapler put_bottles_dustbin
            put_object_cabinet rotate_qrcode scan_object shake_bottle shake_bottle_horizontally stack_blocks_three
            stack_blocks_two stack_bowls_three stack_bowls_two stamp_seal turn_switch
        )
        IFS=,
        export TASK_NAME="${TASK_NAME:-${tasks[*]}}" EPISODES="${EPISODES:-100}"
        export TASK_CONFIG=demo_randomized INSTRUCTION_TYPE=unseen CONTROL_MODE=joint STATE_SOURCE=command
        export OUTPUT_DIR="${EVAL_OUTPUT_DIR:-outputs/robotwin_c2r_absolute_joint_eval}"
        exec bash "$scripts/client_scripts/robotwin_client.sh" "${@:2}"
        ;;
    *)
        echo "Usage: bash $0 {train|server|eval} [CLI overrides]" >&2
        exit 2
        ;;
esac
