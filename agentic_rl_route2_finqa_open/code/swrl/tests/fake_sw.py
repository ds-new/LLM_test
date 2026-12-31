"""Fake ScienceWorldEnv with the same method names as scienceworld 1.2.3 (per SW_API_NOTES.md)."""
GOLD = {"boil": ["open door to kitchen", "go to kitchen", "pour metal pot into metal pot", "activate stove",
                 "focus on water", "look around", "wait1"],
        "find-plant": ["go to greenhouse", "focus on plant", "move plant to box", "wait1", "wait1"],
        "long-task": ["wait1"] * 79 + ["focus on thing"]}
POINTS = {"activate stove": 3, "focus on water": 67, "focus on plant": 50, "focus on thing": 100}
CALLS = {"valid": 0}


class FakeEnv:
    def __init__(self, *a, **k):
        self.task = None

    def get_task_names(self):
        return sorted(GOLD)

    def load(self, task, var=0, simpl="", generateGoldPath=False):
        self.task, self.var = task, var

    def reset(self):
        self.i, self.score, self.moves = 0, 0, 0
        return "This room is called the hallway. " + "x" * (2000 if self.task == "long-task" else 50), self._info()

    def _info(self):
        return {"score": self.score, "moves": self.moves, "valid": self.get_valid_action_object_combinations()}

    def get_valid_action_object_combinations(self):
        CALLS["valid"] += 1
        return ["look around"] * 400

    def step(self, cmd):
        g = GOLD[self.task]
        self.moves += 1
        if cmd.startswith("pour metal pot into metal pot"):
            if self.i < len(g) and g[self.i] == cmd:
                self.i += 1
            return "You can't move something into itself.", 0, False, self._info()
        if cmd not in g and cmd not in ("look around", "inventory", "wait1"):
            return "No known action matches that input.", 0, False, self._info()
        old = self.score
        while self.i < len(g) and g[self.i].startswith("pour metal pot into metal pot"):
            self.i += 1  # the invalid gold step is not needed
        if self.i < len(g) and cmd == g[self.i]:
            self.score += POINTS.get(cmd, 0)
            self.i += 1
        if self.i == len(g):
            self.score = 100
        obs = ("A long room description. " * 60) if cmd == "look around" else f"You did: {cmd}."
        return obs, self.score - old, self.score >= 100, self._info()

    def look(self):
        return "Room: hallway with a door."

    def inventory(self):
        return "In your inventory, you see: an orange"

    def get_task_description(self):
        return f"Your task is to {self.task}."

    def get_gold_action_sequence(self):
        return list(GOLD[self.task])

    def get_variations_train(self):
        return list(range(0, 10 if self.task != "find-plant" else 3))

    def get_variations_dev(self):
        return [100, 101]

    def get_variations_test(self):
        raise AssertionError("test variations must not be requested")


def make():
    return FakeEnv()
