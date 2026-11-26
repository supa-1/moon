"""Legacy tool replaced by the synchronized pipeline."""
if __name__ == "__main__":
    print("旧调试入口已停用。请在 jetson 目录运行：")
    print("  python -m arm_vision.pipeline --segmentation bbox")
    print("  python -m arm_vision.pipeline --segmentation sam2")
    print("  python -m arm_vision.pipeline --camera-only")
    print("离线检查：python -m unittest discover -s ../tests -p 'test_vision*.py' -v")
