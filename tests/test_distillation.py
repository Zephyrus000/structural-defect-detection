from pathlib import Path

import pytest
import torch

from structural_defect_detection.config import ConfigLoader
from structural_defect_detection.engine import CheckpointManager, Trainer
from structural_defect_detection.experiments import ExperimentRunner
from structural_defect_detection.losses.distillation import binary_distillation_loss
from structural_defect_detection.utils import file_hash


def test_soft_targets_mask_ignored_pixels_and_only_train_student():
    student = torch.tensor([[[[0.0, 8.0]]]], requires_grad=True)
    teacher = torch.tensor([[[[2.0, -8.0]]]], requires_grad=True)
    valid = torch.tensor([[[[True, False]]]])
    loss = binary_distillation_loss(student, teacher, valid, temperature=2.0)
    assert loss.item() == pytest.approx(2.77258872)
    loss.backward()
    torch.testing.assert_close(student.grad, torch.tensor([[[[-0.46211716, 0.0]]]]))
    assert teacher.grad is None


def test_distilled_run_resume_and_student_only_inference(real_config, monkeypatch):
    raw = real_config.to_dict()
    raw["loss"]["ph"]["weight"] = 0
    raw["training"]["epochs"] = 1
    teacher_config = ConfigLoader.from_dict(raw)
    output = Path(teacher_config.output.root)
    ExperimentRunner(teacher_config).run("teacher")
    teacher_checkpoint = output / "teacher/checkpoints/best.pt"

    raw["model"].update(name="cnn_only", cnn="efficient")
    raw["training"].update(
        epochs=2, distillation={"teacher_checkpoint": str(teacher_checkpoint)}
    )
    student_config = ConfigLoader.from_dict(raw)
    runner = ExperimentRunner(student_config)
    train_epoch = Trainer._train_epoch

    def interrupt_after_first_epoch(self, epoch):
        if epoch == 1:
            raise RuntimeError("interrupted")
        assert not self.teacher.training
        assert all(not parameter.requires_grad for parameter in self.teacher.parameters())
        return train_epoch(self, epoch)

    with monkeypatch.context() as patch:
        patch.setattr(Trainer, "_train_epoch", interrupt_after_first_epoch)
        with pytest.raises(RuntimeError, match="interrupted"):
            runner.run("student")

    checkpoint = output / "student/checkpoints/last.pt"
    result = runner.run("student", resume=checkpoint)
    assert result["identity"]["teacher_checkpoint_hash"] == file_hash(teacher_checkpoint)
    assert len(result["history"]) == 2
    for entry in result["history"]:
        metrics = entry["training"]
        assert metrics["distillation"] > 0
        assert metrics["total"] == pytest.approx(
            0.7 * (metrics["dice"] + metrics["focal"]) + 0.3 * metrics["distillation"]
        )

    teacher_checkpoint.rename(teacher_checkpoint.with_name("moved-teacher.pt"))
    model, _, state = runner.load_model(checkpoint)
    assert model.processor is None
    assert set(state["model"]) == set(model.state_dict())
    assert model(torch.zeros(1, 3, 48, 48)).shape == (1, 1, 48, 48)


def test_teacher_change_blocks_resume(real_config):
    raw = real_config.to_dict()
    raw["loss"]["ph"]["weight"] = 0
    raw["training"]["epochs"] = 1
    output = Path(real_config.output.root)
    ExperimentRunner(ConfigLoader.from_dict(raw)).run("teacher")
    teacher_checkpoint = output / "teacher/checkpoints/best.pt"
    raw["training"]["distillation"] = {"teacher_checkpoint": str(teacher_checkpoint)}
    runner = ExperimentRunner(ConfigLoader.from_dict(raw))
    runner.run("student")
    state = CheckpointManager.load(teacher_checkpoint)
    state["step"] += 1
    torch.save(state, teacher_checkpoint)
    with pytest.raises(ValueError, match="Checkpoint experiment/data/precision"):
        runner.run("student", resume=output / "student/checkpoints/last.pt")
