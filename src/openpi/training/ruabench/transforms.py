"""RUABench camera mappings and action transforms for training and inference."""

from openpi.policies import aloha_policy
from openpi.policies import libero_policy
import openpi.transforms as tr


def _panda_outputs(data):
    return {"actions": data["actions"][..., :8]}


def panda(model_type):
    mask = tr.make_bool_mask(7, -1)
    repack = tr.RepackTransform(
        {
            "observation/image": "image",
            "observation/wrist_image": "wrist_image",
            "observation/state": "state",
            "actions": "actions",
            "prompt": "prompt",
        }
    )
    return tr.Group(inputs=[repack]), tr.Group(
        inputs=[libero_policy.LiberoInputs(model_type=model_type), tr.DeltaActions(mask)],
        outputs=[tr.AbsoluteActions(mask), _panda_outputs],
    )


def arx5():
    # Left and right gripper widths are absolute metres throughout.
    mask = tr.make_bool_mask(6, -1, 6, -1)
    repack = tr.RepackTransform(
        {
            "images": {key: key for key in ("cam_high", "cam_left_wrist", "cam_right_wrist")},
            "state": "state",
            "actions": "actions",
            "prompt": "prompt",
        }
    )
    return tr.Group(inputs=[repack]), tr.Group(
        inputs=[aloha_policy.AlohaInputs(adapt_to_pi=False), tr.DeltaActions(mask)],
        outputs=[tr.AbsoluteActions(mask), aloha_policy.AlohaOutputs(adapt_to_pi=False)],
    )
