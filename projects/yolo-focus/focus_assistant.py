#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
雪乃专注助手（YOLO 目标检测复刻学习原型）

链路：检测（人 / 书本 / 手机）→ 专注度评分 → 走神提醒 → 学习时段报告

两种检测后端，可插拔：
1. UltralyticsDetector：装有 ultralytics 时，用 yolov8n 在 CPU 上推理
   （参考 https://github.com/ultralytics/ultralytics ，AGPL-3.0，见 README）。
2. SimulatedDetector：无环境时的降级模拟模式，零依赖，用一段确定性的
   示例检测序列演示完整链路。

隐私：本程序不保存摄像头画面、不保存检测截图；报告里只有统计数字。
本文件为原创学习代码，未照抄上游仓库代码。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

# COCO 类别 id（yolov8n 预训练权重使用 COCO 标签体系）
COCO_CLASSES = {0: "person", 67: "cell phone", 73: "book"}
LABEL_ZH = {"person": "人", "cell phone": "手机", "book": "书本"}


@dataclass
class Detection:
    """一次检测结果：类别名 + 置信度 (+ 可选框坐标，模拟模式可为空)。"""

    label: str
    confidence: float
    bbox: Optional[Tuple[float, float, float, float]] = None

    def __str__(self) -> str:
        return f"{LABEL_ZH.get(self.label, self.label)}({self.confidence:.2f})"


class Detector(Protocol):
    """可插拔检测接口：任何后端只要实现 detect() 即可接入评分链路。"""

    name: str

    def detect(self, frame=None) -> List[Detection]:
        ...


# ---------------------------------------------------------------------------
# 后端 1：Ultralytics YOLO（可选依赖，CPU 推理）
# ---------------------------------------------------------------------------
class UltralyticsDetector:
    """用 ultralytics 的 yolov8n 做 CPU 推理，只关心人/手机/书本三类。

    首次运行会自动下载 yolov8n.pt 权重（约 6MB）；弱电脑建议 imgsz=320、
    每隔数帧推理一次。frame 可以是图片路径、numpy 数组或 PIL 图像，
    具体由 ultralytics 支持的类型决定；本类不保存任何画面。
    """

    name = "ultralytics-yolov8n-cpu"

    def __init__(self, weights: str = "yolov8n.pt", imgsz: int = 320,
                 conf: float = 0.35) -> None:
        try:
            from ultralytics import YOLO  # 延迟导入：没装也能跑模拟模式
        except ImportError as exc:  # pragma: no cover - 取决于环境
            raise RuntimeError(
                "未安装 ultralytics。请先 pip install ultralytics，"
                "或直接运行 --demo 使用零依赖模拟模式。"
            ) from exc
        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.conf = conf

    def detect(self, frame=None) -> List[Detection]:  # pragma: no cover
        if frame is None:
            raise ValueError("UltralyticsDetector.detect 需要传入一帧画面/图片路径")
        results = self.model.predict(
            frame, imgsz=self.imgsz, conf=self.conf,
            classes=list(COCO_CLASSES.keys()), device="cpu", verbose=False,
        )
        detections: List[Detection] = []
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                label = COCO_CLASSES.get(cls_id)
                if label is None:
                    continue
                xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
                detections.append(Detection(label, float(box.conf[0]), xyxy))
        return detections


# ---------------------------------------------------------------------------
# 后端 2：模拟检测（零依赖降级，保证完整链路可演示）
# ---------------------------------------------------------------------------
class SimulatedDetector:
    """确定性的示例检测序列：模拟一段 60 秒学习时段。

    时间线（每 tick = 1 秒）：
      0-19s   专注看书：人 + 书本
      20-31s  拿起手机走神：人 + 手机（书本消失）
      32-44s  放下手机，恢复看书：人 + 书本
      45-52s  离座：什么都检测不到
      53-59s  回来继续看书：人 + 书本（手机放在桌边，低置信度偶现）
    """

    name = "simulated-demo"

    def __init__(self) -> None:
        self.tick = 0

    def _scene(self, t: int) -> List[Detection]:
        if t < 20:
            return [Detection("person", 0.93), Detection("book", 0.88)]
        if t < 32:
            return [Detection("person", 0.91), Detection("cell phone", 0.86)]
        if t < 45:
            return [Detection("person", 0.94), Detection("book", 0.90)]
        if t < 53:
            return []
        scene = [Detection("person", 0.92), Detection("book", 0.87)]
        if t % 3 == 0:  # 手机在桌边偶尔被检出，置信度低，不应误报走神
            scene.append(Detection("cell phone", 0.41))
        return scene

    def detect(self, frame=None) -> List[Detection]:
        scene = self._scene(self.tick)
        self.tick += 1
        return scene

    @property
    def total_ticks(self) -> int:
        return 60


# ---------------------------------------------------------------------------
# 专注度评分 + 走神提醒
# ---------------------------------------------------------------------------
@dataclass
class FrameAssessment:
    tick: int
    detections: List[Detection]
    score: float            # 0-100
    state: str              # focused / phone / away / idle
    reminders: List[str] = field(default_factory=list)


class FocusScorer:
    """把逐帧检测结果转成专注度分数，并做带迟滞的走神提醒。

    单帧评分（透明可解释，方便复试讲解）：
      基础 50 分；检测到人 +20；检测到书本 +30；
      手机置信度 >= 0.55 视为在用手机，-45；低置信度手机只 -10；
      没人时上限 20 分。结果截断到 [0, 100]。

    提醒逻辑（避免一帧误检就报警）：
      手机连续出现 >= 3 秒 → 「放下手机」提醒，之后 10 秒冷却；
      连续离座 >= 5 秒 → 「回来学习」提醒，之后 10 秒冷却。
    """

    PHONE_USE_CONF = 0.55
    PHONE_REMIND_AFTER = 3
    AWAY_REMIND_AFTER = 5
    REMINDER_COOLDOWN = 10

    def __init__(self) -> None:
        self._phone_streak = 0
        self._away_streak = 0
        self._last_phone_reminder = -10 ** 9
        self._last_away_reminder = -10 ** 9

    def assess(self, tick: int, detections: Sequence[Detection]) -> FrameAssessment:
        labels = {d.label: max((x.confidence for x in detections
                                 if x.label == d.label), default=0.0)
                  for d in detections}
        has_person = "person" in labels
        has_book = "book" in labels
        phone_conf = labels.get("cell phone", 0.0)
        using_phone = phone_conf >= self.PHONE_USE_CONF

        score = 50.0
        if has_person:
            score += 20
        if has_book:
            score += 30
        if using_phone:
            score -= 45
        elif phone_conf > 0:
            score -= 10
        if not has_person:
            score = min(score, 20.0)
        score = max(0.0, min(100.0, score))

        if not has_person:
            state = "away"
        elif using_phone:
            state = "phone"
        elif has_book:
            state = "focused"
        else:
            state = "idle"

        self._phone_streak = self._phone_streak + 1 if using_phone else 0
        self._away_streak = self._away_streak + 1 if not has_person else 0

        reminders: List[str] = []
        if (self._phone_streak >= self.PHONE_REMIND_AFTER
                and tick - self._last_phone_reminder >= self.REMINDER_COOLDOWN):
            reminders.append("📱 弟弟，放下手机，雪乃姐姐看着你呢，回到书上啦。")
            self._last_phone_reminder = tick
        if (self._away_streak >= self.AWAY_REMIND_AFTER
                and tick - self._last_away_reminder >= self.REMINDER_COOLDOWN):
            reminders.append("🪑 弟弟去哪啦？回来继续学习，雪乃姐姐等你。")
            self._last_away_reminder = tick

        return FrameAssessment(tick, list(detections), score, state, reminders)


# ---------------------------------------------------------------------------
# 学习时段报告
# ---------------------------------------------------------------------------
def build_report(assessments: Sequence[FrameAssessment],
                 backend_name: str) -> Dict:
    if not assessments:
        raise ValueError("没有评估数据，无法生成报告")
    total = len(assessments)
    avg = sum(a.score for a in assessments) / total
    state_seconds: Dict[str, int] = {}
    for a in assessments:
        state_seconds[a.state] = state_seconds.get(a.state, 0) + 1
    phone_events = sum(
        1 for prev, cur in zip([None] + list(assessments), assessments)
        if cur.state == "phone" and (prev is None or prev.state != "phone")
    )
    reminders = [r for a in assessments for r in a.reminders]
    focused_ratio = state_seconds.get("focused", 0) / total

    if avg >= 85:
        grade, comment = "S", "专注拉满，雪乃姐姐很满意。"
    elif avg >= 70:
        grade, comment = "A", "整体很稳，手机再少碰一点就完美了。"
    elif avg >= 55:
        grade, comment = "B", "有点走神，把手机放远一点试试。"
    else:
        grade, comment = "C", "这一段不太专注，休息一下再重新开始吧。"

    return {
        "backend": backend_name,
        "duration_seconds": total,
        "average_focus_score": round(avg, 1),
        "focused_ratio": round(focused_ratio, 3),
        "state_seconds": state_seconds,
        "phone_distraction_events": phone_events,
        "reminder_count": len(reminders),
        "grade": grade,
        "comment": comment,
    }


def print_report(report: Dict) -> None:
    state_zh = {"focused": "专注看书", "phone": "玩手机", "away": "离座", "idle": "在座未看书"}
    print("\n===== 学习时段报告 =====")
    print(f"检测后端：{report['backend']}")
    print(f"时长：{report['duration_seconds']} 秒")
    print(f"平均专注度：{report['average_focus_score']} / 100（评级 {report['grade']}）")
    print(f"专注占比：{report['focused_ratio']:.1%}")
    for state, seconds in sorted(report["state_seconds"].items()):
        print(f"  {state_zh.get(state, state)}：{seconds} 秒")
    print(f"手机走神次数：{report['phone_distraction_events']}")
    print(f"提醒次数：{report['reminder_count']}")
    print(f"雪乃点评：{report['comment']}")


# ---------------------------------------------------------------------------
# 运行模式
# ---------------------------------------------------------------------------
def run_demo() -> Dict:
    """零依赖演示：模拟检测 → 评分 → 提醒 → 报告，完整链路。"""
    detector: Detector = SimulatedDetector()
    scorer = FocusScorer()
    assessments: List[FrameAssessment] = []
    print("雪乃专注助手 · 模拟演示（零依赖，无摄像头、无真实画面）")
    print("时间线：专注看书 → 玩手机走神 → 恢复 → 离座 → 回来\n")
    for tick in range(detector.total_ticks):  # type: ignore[attr-defined]
        detections = detector.detect()
        a = scorer.assess(tick, detections)
        assessments.append(a)
        det_text = "、".join(str(d) for d in detections) or "（无检测）"
        # 只在状态变化或有提醒时打印，避免刷屏
        prev_state = assessments[-2].state if len(assessments) > 1 else None
        if a.state != prev_state or a.reminders:
            print(f"[{tick:>2}s] 检测：{det_text} | 状态：{a.state} | 专注度：{a.score:.0f}")
        for reminder in a.reminders:
            print(f"[{tick:>2}s] 提醒：{reminder}")
    report = build_report(assessments, detector.name)
    print_report(report)
    return report


def run_image(image_path: str) -> Dict:  # pragma: no cover - 需可选依赖
    """对单张图片做一次检测评分（不保存图片副本）。"""
    detector = UltralyticsDetector()
    detections = detector.detect(image_path)
    scorer = FocusScorer()
    a = scorer.assess(0, detections)
    print("检测：", "、".join(str(d) for d in detections) or "（无检测）")
    print(f"状态：{a.state} | 专注度：{a.score:.0f}")
    return {"detections": [(d.label, round(d.confidence, 3)) for d in detections],
            "state": a.state, "score": a.score}


def run_camera(seconds: int = 60, infer_every: int = 15) -> Dict:  # pragma: no cover
    """摄像头实时模式（可选依赖 opencv + ultralytics）。

    隐私：帧只在内存中推理，绝不落盘保存画面；报告只有统计数字。
    弱电脑建议 infer_every 设大一点（如每 15 帧推理一次，约 0.5 秒一次）。
    """
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("摄像头模式需要 opencv-python：pip install opencv-python") from exc
    detector = UltralyticsDetector()
    scorer = FocusScorer()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("打不开摄像头，请检查权限或改用 --demo")
    assessments: List[FrameAssessment] = []
    start = time.time()
    frame_idx = 0
    tick = 0
    try:
        while time.time() - start < seconds:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if frame_idx % infer_every != 0:
                continue
            detections = detector.detect(frame)  # 帧用完即弃，不保存
            a = scorer.assess(tick, detections)
            assessments.append(a)
            print(f"[{tick}s] {'、'.join(str(d) for d in detections) or '（无检测）'}"
                  f" | {a.state} | 专注度 {a.score:.0f}")
            for reminder in a.reminders:
                print("提醒：", reminder)
            tick += 1
    finally:
        cap.release()
    report = build_report(assessments, detector.name)
    print_report(report)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="雪乃专注助手：YOLO 目标检测 → 专注度评分 → 走神提醒 → 时段报告")
    parser.add_argument("--demo", action="store_true",
                        help="零依赖模拟演示（默认行为）")
    parser.add_argument("--image", metavar="PATH",
                        help="对单张图片检测（需要 ultralytics）")
    parser.add_argument("--camera", action="store_true",
                        help="摄像头实时模式（需要 ultralytics + opencv，不保存画面）")
    parser.add_argument("--seconds", type=int, default=60,
                        help="摄像头模式时长（秒，默认 60）")
    parser.add_argument("--report-json", metavar="PATH",
                        help="把时段报告统计写入 JSON（不含任何画面）")
    args = parser.parse_args(argv)

    try:
        if args.image:
            result = run_image(args.image)
        elif args.camera:
            result = run_camera(seconds=args.seconds)
        else:
            result = run_demo()
    except RuntimeError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    if args.report_json:
        with open(args.report_json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        print(f"\n报告已写入 {args.report_json}（仅统计数字，无画面）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
