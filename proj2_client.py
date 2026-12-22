#!/usr/bin/env python3
"""Proj2 student skeleton: one program, one student account.

    python -m pip install requests
    python proj2_client.py --student-id YOUR_STUDENT_ID
    python proj2_client.py --student-id YOUR_STUDENT_ID --week 2

Week 1 is the default. Week 2 opens on 23 October 2026, 00:00 KST.
To test both networks, run the same file in two terminals, one per week.

Edit only the Algorithm class. Each teammate runs their own copy on their own
computer, and teammates may use different algorithms. All teammates must keep
running their programs until the 1,000-round attempt finishes.

For each round, the client calls choose_bid(observation), submits your bid,
waits for all teammates, then calls on_result(result) with your feedback.
The same Algorithm object is reused: store values on self to remember them
between rounds. Login, requests, waiting and retries are handled for you.
"""
import argparse
import time

import requests


# ---------- Your work: edit the methods in this class ----------
class Algorithm:
    """Block-aware AIMD

    공통: 손실 비율 r = delivered/bid (= 대역폭 W / 팀 합계 B, 팀원 모두 같은 값을 본다)
      - r >= DIP_RATIO 인 손실 = 살짝 넘친 '혼잡'  -> level 을 내 실제 몫(delivered)으로 맞춤
      - r <  DIP_RATIO 인 손실 = 대역폭이 꺼진 '급락' -> level 은 그대로 기억, 나쁜 구간 모드로
    Week 1 (안정적): 급락이 없으므로 AIMD 로만 동작. 손실이 나면 조금(STEP*DOWN) 내리고,
      손실이 없으면 +STEP. 연속 성공이 길면(팀원이 끝나 대역폭이 빈 경우) 증가 폭을 키운다.
    Week 2 (좋은/나쁜 구간 교대, 각 구간 3~8 라운드):
      - 나쁜 구간 모드: 처음 MIN_BLOCK 라운드는 확실히 나쁨 -> SMALL 만 보냄.
        그 뒤로는 level*PROBE_FRAC 만큼 '떠보기'. 손실이 없으면 좋은 구간이 시작된 것 -> 다음 라운드 level 로 복귀.
      - 구간 최대 길이(MAX_BLOCK)를 이용: 좋은 구간이 MAX_BLOCK 라운드 지나면 다음은 반드시 나쁨 -> 미리 줄임,
        나쁜 구간이 MAX_BLOCK 라운드 지나면 다음은 반드시 좋음 -> 떠보기 없이 바로 level.
      - 이런 '시간 규칙'은 떠보기가 실패하는 것(=나쁜 구간이 계속됨)을 한 번이라도 본 뒤에만 켠다.
        Week 1 에서는 절대 켜지지 않는다.
    """
    LOG_TAG = "FINAL"
    DIP_RATIO = 0.5
    STEP = 0.3
    STEP_W2 = 1.0
    ACC_N = 6
    ACC_MAX = 4
    BACKOFF = 1.0
    QT = True
    DOWN = 2.0
    RESET_R = 0.8
    PROBE = 3
    PROBE_FRAC = 0.22
    PROBE_OK = 0.9
    SMALL = 2
    MIN_BLOCK = 3
    MAX_BLOCK = 8
    PRE_K = 8
    SKIP_K = ()

    def __init__(self):
        self.level = 4.0
        self.slow_start = True
        self.mode = "good"
        self.good_k = 0
        self.bad_k = 0
        self.blocky = False
        self.kind = "full"
        self.from_probe = False
        self.streak = 0
        self._log_init()

    def choose_bid(self, observation: dict) -> int:
        remaining = observation["player"]["remaining"]
        if remaining <= 0:
            return 0
        if self.mode == "good":
            self.kind, want = "full", self.level
        elif self.blocky and (self.bad_k < self.MIN_BLOCK or self.bad_k in self.SKIP_K):
            self.kind, want = "small", self.SMALL
        elif self.blocky and self.bad_k >= self.MAX_BLOCK:
            self.kind, want = "full", self.level
        else:
            self.kind, want = "probe", max(self.PROBE, self.level * self.PROBE_FRAC)
        return max(1, min(int(round(want)), remaining))

    def _to_good(self, k, from_probe):
        self.mode, self.good_k, self.from_probe = "good", k, from_probe

    def _to_bad(self, k):
        self.mode, self.bad_k, self.good_k = "bad", k, 0

    def on_result(self, result: dict) -> None:
        self._log(result)
        bid = result["bid"]
        if bid == 0:
            return
        delivered = result["delivered"]
        lost = result["lost"] > 0
        dip = lost and delivered / bid < self.DIP_RATIO

        if self.mode == "bad":
            ratio = delivered / bid
            if self.kind == "probe":
                # 떠보기는 좋은 구간 대역폭보다 훨씬 작다 -> 손실이 나면 아직 나쁜 구간
                # (팀원이 많이 보내 살짝 넘친 정도(r >= PROBE_OK)는 좋은 구간으로 본다)
                if not lost or ratio >= self.PROBE_OK:
                    self._to_good(1, True)
                    return
                self.blocky = True                # 나쁜 구간이 이어짐을 확인
                self.bad_k += 1
                return
            if self.kind == "full":
                if not dip:
                    self._to_good(1, True)
                    if lost:
                        self._congestion(delivered, bid)
                    return
                self.bad_k = self.MIN_BLOCK       # 최대 길이 가정이 어긋난 경우: 계속 떠보기
                return
            self.bad_k += 1                       # small: 확실히 나쁜 라운드
            return

        # ----- good mode -----
        if dip:
            if self.from_probe and self.good_k <= 1:
                if self.blocky:
                    # 떠보기가 '거짓 통과'였음 (나쁜 구간 계속) -> 나쁜 구간으로 복귀, level 유지
                    self._to_bad(max(self.MIN_BLOCK, self.bad_k + 1))
                    return
                # Week 1 등: 떠보기는 되는데 level 에서 크게 넘침 -> 사실은 혼잡
                self._congestion(delivered, bid)
                self.good_k += 1
                self.from_probe = False
                return
            self._to_bad(1)                       # 진짜 급락: level 은 그대로 기억
            return
        self.from_probe = False
        if lost:
            self.streak = 0
            self._congestion(delivered, bid)
        elif bid >= int(round(self.level)):
            self.streak += 1
            if self.slow_start:
                self.level *= 2
            elif self.blocky:
                self.level += self.STEP_W2
            else:
                # 연속 성공이 길어지면(팀원이 끝나서 대역폭이 빈 경우 등) 증가 폭을 키움
                boost = 2 ** min(self.ACC_MAX, self.streak // self.ACC_N) if self.ACC_N else 1
                self.level += self.STEP * boost
        self.good_k += 1
        if self.blocky and self.good_k >= self.PRE_K:
            self._to_bad(0)                       # 다음 라운드는 반드시 나쁜 구간

    def _congestion(self, delivered, bid):
        if self.slow_start:
            self.slow_start = False
            self.level = max(1.0, float(delivered), bid / 2.0)
        elif self.QT and not self.blocky and delivered / bid >= self.RESET_R:
            # 살짝 넘침(Week 1): 한 번에 STEP*DOWN 만 내림 -> 손실 확률이 약 1/(1+DOWN) 인 지점에 머묾
            # (패널티 1.5배를 감안하면 손실이 너무 잦지도, 대역폭을 놀리지도 않는 수준)
            self.level = max(1.0, self.level - self.STEP * self.DOWN)
        else:
            self.level = max(1.0, delivered * self.BACKOFF)

    # ----- 연습용 기록 기능 (제출할 때는 지워도 됨) -----
    def _log_init(self):
        self._log_file = None
        try:
            import os, time
            os.makedirs("logs", exist_ok=True)
            path = os.path.join("logs", "%s_%s_%d.csv" % (self.LOG_TAG, time.strftime("%m%d_%H%M%S"), os.getpid()))
            self._log_file = open(path, "w", encoding="utf-8")
            self._log_file.write("round,bid,delivered,lost,penalty,before,after\n")
        except Exception:
            self._log_file = None

    def _log(self, r):
        if self._log_file is None:
            return
        try:
            self._log_file.write("%d,%d,%d,%d,%d,%d,%d\n" % (
                r["round"], r["bid"], r["delivered"], r["lost"], r["penalty"], r["before"], r["after"]))
            self._log_file.flush()
        except Exception:
            pass


# ---------- HTTP client: leave the code below unchanged ----------
# You can implement your controller using only the class above.
# This section logs in, submits one bid per round and retrieves your feedback.
# When remaining reaches 0, it skips choose_bid() and submits 0 automatically;
# keep the program running so your team can complete all 1,000 rounds.
def run(base, student_id, password, poll_seconds=0.1, week=1):
    url = base.rstrip("/")
    if not url.endswith("/proj2"):
        url += "/proj2"
    with requests.Session() as http:
        def request(method, path, **kwargs):
            # Select the week on every request; two programs can use the same ID.
            kwargs["params"] = {**kwargs.get("params", {}), "week": week}
            # If a response is lost, retry the exact same request safely.
            while True:
                try:
                    response = http.request(method, url + path, timeout=(3, 10), **kwargs)
                    if response.status_code >= 500:
                        response.raise_for_status()
                    if not response.ok:
                        raise RuntimeError(response.json().get("error", "Request failed."))
                    return response.json()
                except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
                    print(f"[{student_id}] Connection interrupted; retrying.")
                    time.sleep(1)

        request("POST", "/login", json={"student_id": student_id, "password": password})
        state = request("GET", "/api/me")
        if not state["player"]:
            raise RuntimeError("Your student ID has not been assigned to a team.")
        run_id = request("POST", "/api/ready", json={"run_id": state["run_id"]})["run_id"]
        algorithm, seen_round = Algorithm(), 0
        print(f"[{student_id}] Week {week} connected. Waiting for every teammate's own program.")

        def feedback(result):
            nonlocal seen_round
            # Polling/retries can return the same result; process it only once.
            if result["round"] <= seen_round:
                return
            algorithm.on_result(result)
            seen_round = result["round"]
            print(f"[{student_id}] R{seen_round:04d} bid={result['bid']} delivered={result['delivered']} "
                  f"lost={result['lost']} penalty={result['penalty']} left={result['after']}")

        while True:
            state = request("GET", "/api/me", params={"after_round": seen_round})
            if state["run_id"] != run_id:
                raise RuntimeError("Your team prepared another attempt. Restart your program to join it.")
            for result in state["player"]["history"]:
                # Also recover any missed feedback when joining an active run.
                feedback(result)
            if state["phase"] == "aborted":
                raise RuntimeError(state["abort_reason"] + " Restart all teammates' programs to retry.")
            if state["phase"] == "finished":
                print(f"[{student_id}] Week {week} completed. Team standing:", state.get("standing"))
                return state["grade"]
            player = state["player"]
            amount = player["bid"]  # Resume a request already accepted by the server.
            if amount is None:
                amount = 0 if player["remaining"] == 0 else algorithm.choose_bid(state)
            if type(amount) is not int or not 0 <= amount <= player["remaining"]:
                raise ValueError("choose_bid must return an integer from 0 to your remaining data.")
            receipt = request("POST", "/api/bid", json={"run_id": run_id, "round": state["round"], "bid": amount})
            while receipt["status"] == "waiting":
                # Your bid is accepted; wait until every teammate has submitted.
                time.sleep(poll_seconds)
                receipt = request("GET", "/api/result", params={"run_id": run_id, "round": state["round"]})
            feedback(receipt["result"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--student-id", required=True, help="Your own student ID.")
    parser.add_argument("--base-url", default="http://www.toysugang.korea.ac.kr")
    parser.add_argument("--week", type=int, choices=[1, 2], default=1, help="Network to use (default: 1).")
    args = parser.parse_args()
    try:
        run(args.base_url, args.student_id, "YOUR_PASSWORD", week=args.week)
    except KeyboardInterrupt:
        print("Client stopped. Missing requests for 60 seconds will stop your team's attempt.")
    except (RuntimeError, ValueError, requests.RequestException) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
