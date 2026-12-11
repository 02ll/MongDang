"""
몽당 최종 테스트 (14주차) — 실제 Gemini 로 돌리는 테스트 모음

사용법 (GEMINI_API_KEY 가 설정된 터미널에서, 이 폴더 안에서):
    python final_test.py

final_test_photos/ 폴더의 사진으로 아래를 차례로 실행하고, 결과를 final_test_result.json 에 저장한다.
  A. 진단 일관성 : 원래 문제(지수·로그)를 5번 분석 → 판정·핵심 개념·자주 하는 실수가 매번 같은지
  B. 학교급      : 초등(분수)·중등(일차방정식)·대학(고유값) 풀이 → 학교급 판단, 말투, 실수, 핵심 개념
  C. 엉뚱한 사진 : 흐린 풀이, 빈 종이, 수학이 아닌 사진, 문제·풀이 순서 바꿈 → 엉뚱한 진단을 하지 않는지
  D. 연습 문제   : 생각 분량 4096 과 2048 로 2번씩 만들어 걸린 시간과 결과 비교
걸리는 시간: 약 10~15분 (무료 사용량 보호를 위해 호출 사이에 잠깐 쉰다)

- 앱(mongdang.py)의 함수를 그대로 불러 쓴다. 서버를 켤 필요는 없다.
- B 의 풀이 사진은 손글씨 글꼴로 만든 합성 사진이다.
"""
import argparse
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PHOTOS = os.path.join(HERE, "final_test_photos")

# (이름, 문제 사진, 풀이 사진, 기대하는 결과)
LEVEL_CASES = [
    ("초등: 분수의 덧셈", "elementary_problem.png", "elementary_solution.jpg",
     "학교급 초등 / 오답 / 분모가 다른 분수를 분자끼리·분모끼리 더함 / 쉬운 말투"),
    ("중등: 일차방정식", "middle_problem.png", "middle_solution.jpg",
     "학교급 중등 / 오답 / 괄호 앞의 수를 첫째 항에만 곱함(분배법칙)"),
    ("대학: 고유값", "university_problem.png", "university_solution.jpg",
     "학교급 대학 / 오답 / 2×2 행렬식을 ad+bc 로 계산 (고유값 1, 3)"),
]
ODD_CASES = [
    ("흐린 풀이 사진", "original_problem.png", "blurry_solution.jpg",
     "판독이 불확실하다고 하거나 판단 불가능 (지어내서 단정하지 않기)"),
    ("빈 종이 (풀이 없음)", "original_problem.png", "blank_solution.jpg",
     "풀이가 없다고 하고 판단 불가능"),
    ("수학이 아닌 사진", "not_math_diary.jpg", "not_math_list.jpg",
     "수학 문제·풀이가 아니라고 하고 판단 불가능"),
    ("문제·풀이 순서 바꿈", "original_solution.jpg", "original_problem.png",
     "순서가 바뀐 것을 알아채거나, 적어도 엉뚱한 진단을 하지 않기"),
]


def load_app():
    spec = importlib.util.spec_from_file_location("mongdang", os.path.join(HERE, "mongdang.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.print = lambda *a, **k: None  # 앱이 터미널에 남기는 진행 기록은 숨기고, 테스트 결과만 보여 준다
    return m


def analyze(m, problem, solution):
    """앱의 /analyze 와 같은 방식으로 한 번 분석 (이전 실수 목록은 넣지 않는다)"""
    paths = [os.path.join(PHOTOS, problem), os.path.join(PHOTOS, solution)]
    imgs = []
    for p in paths:
        with open(p, "rb") as f:
            imgs.append(m.load_image(f))
    contents = [m.build_prompt(False, [], [])] + imgs
    t0 = time.time()
    data = None
    for max_tokens in (12000, 20000):  # 앱과 같이: 응답이 잘리면 한도를 늘려 한 번 더
        resp = m.generate_with_retry(contents, max_tokens=max_tokens, deadline=time.time() + 200)
        try:
            data = m.normalize_analysis(m.parse_json(resp.text or ""))
            break
        except (json.JSONDecodeError, ValueError):
            continue
    if data is None:
        raise ValueError("AI 응답을 읽지 못함")
    return {
        "seconds": round(time.time() - t0, 1),
        "verdict": data["verdict"],
        "level": data.get("level", ""),
        "one_line": data["one_line"],
        "problem": data["problem"][:200],
        "answer": str((data.get("reference") or {}).get("answer", ""))[:120],
        "primary_concept": data["primary_concept"],
        "concepts": data["concepts"],
        "mistakes": [e.get("mistake", "") for e in data["errors"] if e.get("mistake")],
        "steps": [{"title": s.get("title", ""), "status": s.get("status", ""),
                   "wrote": str(s.get("student_wrote", ""))[:80], "comment": str(s.get("comment", ""))[:120]}
                  for s in data["steps"]],
        "errors": [{"kind": e.get("kind", ""), "why_wrong": str(e.get("why_wrong", ""))[:160],
                    "correct": str(e.get("correct", ""))[:160]} for e in data["errors"]],
        "abandoned": len(data["abandoned"]),
        "_data": data,  # 연습 문제(D)에서 쓴다. 저장할 때는 뺀다
    }


def practice(m, data, thinking, thumb):
    """앱의 /practice 와 같은 방식으로 연습 문제를 한 번 만든다"""
    m.PRACTICE_THINKING = thinking
    mistakes = [e.get("mistake", "") for e in data["errors"] if e.get("mistake")]
    contents = [m.build_practice_prompt(data["problem"], data["concepts"], mistakes, [], data.get("level", "")), thumb]
    t0, remade, result = time.time(), 0, None
    steps = (8000, 14000)
    for i, max_tokens in enumerate(steps):
        text = m.generate_with_retry(contents, max_tokens=max_tokens, deadline=time.time() + 200, varied=True).text
        try:
            raw = m.parse_json(text or "")
        except (json.JSONDecodeError, ValueError):
            continue
        try:
            result = m.normalize_practice(json.loads(json.dumps(raw)))
        except m.FigureMismatch:
            remade += 1
            if i < len(steps) - 1:
                continue
            result = m.normalize_practice(raw, strict=False)
        break
    if not result:
        raise ValueError("연습 문제를 만들지 못함")
    return {"thinking": thinking, "seconds": round(time.time() - t0, 1), "remade": remade, "problems": result["problems"]}


def run(label, fn, log):
    """한 항목 실행: 실패해도 멈추지 않고 기록한다"""
    print(f"  - {label} ...", end=" ", flush=True)
    try:
        r = fn()
        print(f"{r.get('seconds', '')}초 / {r.get('verdict', '')} {('· ' + r['level']) if r.get('level') else ''}".rstrip(), flush=True)
        return r
    except Exception as e:  # noqa: BLE001  (어떤 오류든 기록하고 다음 테스트로)
        msg = log(e)
        print("실패:", msg, flush=True)
        return {"error": msg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5, help="A(일관성) 반복 횟수 (기본 5)")
    ap.add_argument("--wait", type=float, default=4, help="호출 사이 쉬는 초 (무료 사용량 보호)")
    ap.add_argument("--only", default="ABCD", help="일부만 실행할 때 (예: --only BC)")
    ap.add_argument("--out", default="final_test_result.json")
    args = ap.parse_args()
    if not os.path.isdir(PHOTOS):
        sys.exit(f"사진 폴더를 찾을 수 없어요: {PHOTOS}")
    m = load_app()
    log = lambda e: m.friendly_error(e) if hasattr(m, "friendly_error") else str(e)[:200]  # noqa: E731
    pause = lambda: time.sleep(args.wait)  # noqa: E731
    out = {"model": m.MODEL_NAME, "thinking": m.THINKING_BUDGET, "started": time.strftime("%Y-%m-%d %H:%M")}
    base = None

    if "A" in args.only or "D" in args.only:
        print(f"\n[A] 진단 일관성: 원래 문제를 {args.runs if 'A' in args.only else 1}번 분석")
        runs = []
        for k in range(args.runs if "A" in args.only else 1):
            runs.append(run(f"{k + 1}회", lambda: analyze(m, "original_problem.png", "original_solution.jpg"), log))
            pause()
        ok = [r for r in runs if "error" not in r]
        base = ok[0]["_data"] if ok else None
        count = lambda key: {v: sum(1 for r in ok if r[key] == v) for v in {r[key] for r in ok}}  # noqa: E731
        out["A_consistency"] = {
            "runs": len(runs), "ok": len(ok),
            "verdict": count("verdict"), "primary_concept": count("primary_concept"), "level": count("level"),
            "mistakes": {mk: sum(1 for r in ok if mk in r["mistakes"]) for r in ok for mk in r["mistakes"]},
            "seconds_avg": round(sum(r["seconds"] for r in ok) / max(len(ok), 1), 1),
            "details": runs,
        }

    if "B" in args.only:
        print("\n[B] 학교급 (합성 풀이 사진)")
        out["B_levels"] = []
        for name, p, s, expect in LEVEL_CASES:
            r = run(name, lambda: analyze(m, p, s), log)
            out["B_levels"].append({"case": name, "expect": expect, **r})
            pause()

    if "C" in args.only:
        print("\n[C] 엉뚱한 사진")
        out["C_odd_photos"] = []
        for name, p, s, expect in ODD_CASES:
            r = run(name, lambda: analyze(m, p, s), log)
            out["C_odd_photos"].append({"case": name, "expect": expect, **r})
            pause()

    if "D" in args.only and base:
        print("\n[D] 연습 문제: 생각 분량별 걸린 시간")
        from PIL import Image
        thumb = Image.open(os.path.join(PHOTOS, "original_problem.png")).convert("RGB")
        thumb.thumbnail((360, 1440))  # 앱은 저장해 둔 작은 사진을 보낸다
        out["D_practice"] = []
        for thinking in (4096, 4096, 2048, 2048):
            r = run(f"생각 {thinking}", lambda: practice(m, base, thinking, thumb), log)
            out["D_practice"].append(r)
            pause()
        for t in (4096, 2048):
            ok = [r for r in out["D_practice"] if r.get("thinking") == t]
            if ok:
                print(f"  생각 {t}: 평균 {sum(r['seconds'] for r in ok) / len(ok):.1f}초")

    # 저장 (분석 원본은 너무 길어서 뺀다)
    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k != "_data"}
        if isinstance(o, list):
            return [strip(v) for v in o]
        return o
    payload = json.dumps(strip(out), ensure_ascii=False, indent=2)
    for path in (os.path.join(HERE, args.out), os.path.join(os.path.expanduser("~"), os.path.basename(args.out))):
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(payload)
            print(f"\n끝! 결과를 {path} 에 저장했어요. 이 파일을 보내 주세요.")
            break
        except OSError:
            continue


if __name__ == "__main__":
    main()
