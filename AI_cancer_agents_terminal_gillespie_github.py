#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# =============================================================================
# GitHub user notes
# =============================================================================
# This script simulates an ecology of neural-network agents distributed across
# synthetic task environments. Agents train locally, are evaluated by task-specific
# error metrics, and then undergo ecological events such as death, migration,
# replication, mutation and recruitment. The code supports both a continuous-time
# Gillespie SSA mode and a legacy fixed-step mode, writes CSV summaries, and can
# generate publication-ready PDF diagnostics in headless/HPC settings.



from __future__ import annotations

import argparse
import gc
import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# ---- Thread caps / HPC hardening -------------------------------------------------
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

tf.get_logger().setLevel("ERROR")

try:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except Exception:
    pass

# ---- Global state used by the ecology -------------------------------------------
fitcost: float = 0.0
Kres: float = 0.0
imm_effort: float = 0.0

# ---- Hand-editable defaults ------------------------------------------------------
DEFAULT_NENV = 6
DEFAULT_KISTART = 30.0    # carrying capacity K for each environment at start
DEFAULT_EXTRA_K = 50.0    # default reservoir Kres
DEFAULT_K0 = DEFAULT_EXTRA_K + DEFAULT_NENV * DEFAULT_KISTART    # default total K
DEFAULT_EPOCHS_PER_K = 0.5

CONFIG: Dict[str, object] = {
    # Mode
    "gillespie": True,

    # Core ecology / selection
    "alpha": 0.0,     # selection pressure
    "mutation_rate": 0.0,   # rate at which architectures "mutate", i.e. randomly change.
    "migration_rate": 1.0,  # rate at which an agent changes environment, randomly selecing another one.
    "recruit_prob": 0.0,       # rate at which an agent changes carrying capacity K in its environment: K -> K + dK, reducing reservoir Kres or K in other environments 
    "r0": 4.0,  # plain net replication rate
    "Kistart": DEFAULT_KISTART,
    "K0": DEFAULT_K0,
    "dK": 5,  # amount of change of K per recruitment event
    "fitcost0": 0.0,   # legacy for this version
    "imm_effort0": 0.0,    # legacy for this version

    # Problem size
    "n_agents": 60,  # initial number of agents per environment in total pool
    "nenv": DEFAULT_NENV,  # total number of environments
    "env_type": "classification_only",  # random | classification_only | classification_and_regression
    "x_size": 10,   # size of data input vector
    "y_size": 5,    # size of data output vector
    "ndata": 200,    # number of data points
    "nterms": 10,    # legacy for this version
    "output_noise": 0.1,    # noise added to latent output data functions

    # Learning
    "epochs_per_K": DEFAULT_EPOCHS_PER_K,

    # Initial condition
    "random_initial_architecture": True,   # if True, initial architectures are randomly an uniformly chosen. If False, all agents have the same initial architecture
    "init_layer_max": 6,    # maximal initial layer number if architectures are randomly sampled

    # Simulation horizon
    "iterations": 51,   # time steps for discrete time simulations
    "tmax": None,    # runtime for continuous time simulations. Equal to iterations if "None".
    "sample_dt": 1.0,  # time step size for discrete-time simulations

    # Selection pressure
    "rmse_mid": 0.0,  # legacy in this version

    # Repro / outputs
    "inherit_weights": False,  # if True, agant offspring inherits neural network weights. If False, weights are newly initialised.
    "output_prefix": None,
    "no_plots": False,
    "seed": 11,      # random number seed
    "run_repeats": 5,  # number of independent repeats for ordinary (non-sweep) runs

    # Sweep defaults
    "sweep": False,
    "sweep_x": "alpha",
    "sweep_y": "mutation_rate",
    "sweep_x_grid": None,
    "sweep_y_grid": None,
    "sweep_repeats": 1,  # number of locally run sweeps. Not used if sweeps are run externally through a job distributer.
}

# Compute costly multi-task architecture metrics only every N samples (forward-filled between).
MULTITASK_METRIC_EVERY = 50


ARCHITECTURE_DISTRIBUTION_TOP_N = 8
TASK_TYPES = ["regression", "class_argmax", "class_blobs", "class_quadrant"]
TASK_GROUP = {
    "regression": "regression",
    "class_argmax": "argmax",
    "class_blobs": "gaussian_blob",
    "class_quadrant": "orthant",
}
ENV_TYPE_CHOICES = ["random", "classification_only", "classification_and_regression"]

# ---- Architecture / mutation choice sets -------------------------------------------
# Keep these central so that initial-condition randomisation and mutations share
# the same option sets.
MUTATION_LAYER_DELTA_CHOICES = [-1, 1]
MUTATION_NODE_DELTA_CHOICES = [-8, -4, 4, 8]
ACTIVATION_CHOICES = ["relu", "sigmoid", "tanh"]
OPTIMIZER_CHOICES = ["adam", "sgd", "rmsprop"]

# For random initial architectures we sample from the mutation-reachable space.
# Nodes mutate in steps of 4 or 8 with clipping to [8, 256]. This makes all
# multiples of 4 between 8 and 256 reachable, so we sample uniformly from that set.
# Layers mutate by +/-1 with a lower bound 1; for the initial condition we cap
# layers to a modest range to avoid very deep networks at t=0.
INIT_LAYER_MIN = 1
INIT_LAYER_MAX_DEFAULT = 8
NODE_MIN = 8
NODE_MAX = 256
NODE_STEP = 4

# Public helper: construct the initial neural-network architecture for an agent.
# When randomisation is enabled, values are sampled from the same finite design
# space used by mutation so that initial diversity and evolutionary novelty are comparable.
def sample_initial_architecture(
    random_initial_architecture: bool,
    init_layer_max: int = INIT_LAYER_MAX_DEFAULT,
) -> Dict[str, object]:
    """Return architecture kwargs (m, nodes, activation, optimizer).

    If random_initial_architecture is False, this returns deterministic defaults
    matching AI_Agent.__init__.

    If True, draw from the same option sets used during mutation events (with
    layers capped by init_layer_max).
    """
    if not random_initial_architecture:
        return {"m": 8, "nodes": 256, "activation": "relu", "optimizer": "adam"}
    init_layer_max = max(int(INIT_LAYER_MIN), int(init_layer_max))
    m = random.randint(int(INIT_LAYER_MIN), int(init_layer_max))
    nodes = random.choice(list(range(NODE_MIN, NODE_MAX + NODE_STEP, NODE_STEP)))
    activation = random.choice(ACTIVATION_CHOICES)
    optimizer = random.choice(OPTIMIZER_CHOICES)
    return {"m": int(m), "nodes": int(nodes), "activation": str(activation), "optimizer": str(optimizer)}




# Convert probabilities specified per unit time into exponential-event rates for the
# Gillespie simulation. This keeps CLI-level probabilities interpretable while using
# continuous-time event sampling internally.
def prob_to_rate(p: float) -> float:
    """Convert a per-unit-time probability to a continuous-time rate.

    If p > 1, treat it as an already-specified rate.
    """
    if p is None:
        return 0.0
    p = float(p)
    if p <= 0.0:
        return 0.0
    if p > 1.0:
        return p
    if p >= 1.0:
        return 1e12
    return -math.log(1.0 - p)


# Parse comma-separated numerical grids supplied to sweep arguments.
def _parse_csv_floats(s: Optional[str]) -> Optional[List[float]]:
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    return [float(p.strip()) for p in s.split(",") if p.strip()]


# Resolve the RMSE/accuracy selection midpoint, using alpha as a fallback scale.
def _resolve_rmse_mid(alpha_val: float, rmse_mid_val: Optional[float]) -> float:
    if rmse_mid_val is None:
        return (1.0 / alpha_val) if alpha_val > 0 else 1.0
    return float(rmse_mid_val)


# Resolve the simulation horizon shared by discrete-time and Gillespie modes.
def _resolve_tmax(tmax_val: Optional[float], iterations_val: int) -> float:
    return float(tmax_val) if tmax_val is not None else float(iterations_val)


# Map user-facing environment presets to the canonical environment construction schemes.
def resolve_env_scheme(env_type_or_scheme: Optional[str]) -> str:
    s = str(env_type_or_scheme or "classification_and_regression").strip().lower()
    if s == "balanced_2each":
        return "balanced_2each"
    if s == "class_only_2each":
        return "class_only_2each"
    if s == "classification_only":
        return "class_only_2each"
    if s == "classification_and_regression":
        return "balanced_2each"
    if s == "random":
        return "random"
    return "balanced_2each"


@dataclass
# Environment stores one task/data-generating process and its current carrying capacity.
# It owns the training/test data used by agents assigned to that environment.
class Environment:
    id: str
    task_type: str
    x_size: int
    y_size: int
    ndata: int
    nterms: int
    output_noise: float
    alpha: float
    K: float

    nagents: int = 0
    y_mean: float = 0.0
    y_std: float = 1.0

    def __post_init__(self) -> None:
        self._make_dataset()

    def incr(self, dK: int) -> None:
        self.K = float(self.K) + float(dK)

    def _make_dataset(self) -> None:
        rng = np.random.default_rng()
        n_train = int(self.ndata)
        n_test = max(100, self.ndata // 2)
        Xtr = rng.normal(size=(n_train, self.x_size)).astype(np.float32)
        Xte = rng.normal(size=(n_test, self.x_size)).astype(np.float32)

        if self.task_type == "regression":
            W1 = rng.normal(size=(self.x_size, self.y_size)).astype(np.float32)
            W2 = rng.normal(size=(self.x_size, self.y_size)).astype(np.float32)
            b = rng.normal(size=(self.y_size,)).astype(np.float32)
            Ytr_raw = np.tanh(Xtr @ W1) + 0.4 * np.sin(Xtr @ W2) + b
            Yte_raw = np.tanh(Xte @ W1) + 0.4 * np.sin(Xte @ W2) + b
            noise = float(self.output_noise)
            Ytr_raw = Ytr_raw + noise * rng.normal(size=Ytr_raw.shape)
            Yte_raw = Yte_raw + noise * rng.normal(size=Yte_raw.shape)

            self.y_mean = float(np.mean(Ytr_raw))
            self.y_std = float(np.std(Ytr_raw))
            if self.y_std <= 1e-12:
                self.y_std = 1.0
            Ytr = ((Ytr_raw - self.y_mean) / self.y_std).astype(np.float32)
            Yte = ((Yte_raw - self.y_mean) / self.y_std).astype(np.float32)

            self.input_matrix_train = Xtr
            self.input_matrix_test = Xte
            self.output_matrix_train = Ytr
            self.output_matrix_test = Yte
            self.output_matrix_test_raw = Yte_raw.astype(np.float32)
            return

        if self.task_type == "class_argmax":
            logits_tr = Xtr[:, : self.y_size]
            logits_te = Xte[:, : self.y_size]
            y_tr = np.argmax(logits_tr, axis=1)
            y_te = np.argmax(logits_te, axis=1)
            Ytr = tf.keras.utils.to_categorical(y_tr, num_classes=self.y_size).astype(np.float32)
            Yte = tf.keras.utils.to_categorical(y_te, num_classes=self.y_size).astype(np.float32)
        elif self.task_type == "class_blobs":
            centers = rng.normal(scale=2.0, size=(self.y_size, self.x_size)).astype(np.float32)
            y_tr = rng.integers(0, self.y_size, size=n_train)
            y_te = rng.integers(0, self.y_size, size=n_test)
            Xtr = centers[y_tr] + 0.8 * rng.normal(size=(n_train, self.x_size))
            Xte = centers[y_te] + 0.8 * rng.normal(size=(n_test, self.x_size))
            Xtr = Xtr.astype(np.float32)
            Xte = Xte.astype(np.float32)
            Ytr = tf.keras.utils.to_categorical(y_tr, num_classes=self.y_size).astype(np.float32)
            Yte = tf.keras.utils.to_categorical(y_te, num_classes=self.y_size).astype(np.float32)
        elif self.task_type == "class_quadrant":
            Ytr = (Xtr[:, : self.y_size] > 0).astype(np.float32)
            Yte = (Xte[:, : self.y_size] > 0).astype(np.float32)
        else:
            raise ValueError(f"Unknown task_type: {self.task_type}")

        self.input_matrix_train = Xtr
        self.input_matrix_test = Xte
        self.output_matrix_train = Ytr
        self.output_matrix_test = Yte
        self.output_matrix_test_raw = None


# Build the list of environments used in a run. The default balanced scheme creates
# a mix of regression and classification tasks; classification-only mode excludes
# regression tasks while preserving task diversity.
def make_environments(
    *,
    nenv: int,
    output_noise: float,
    nterms: int,
    ndata: int,
    x_size: int,
    y_size: int,
    alpha: float,
    Kistart: float,
    env_scheme: str = "balanced_2each",
) -> List[Environment]:
    envs: List[Environment] = []
    env_scheme = resolve_env_scheme(env_scheme)

    if env_scheme == "balanced_2each":
        task_cycle = ["regression", "class_argmax", "class_blobs", "class_quadrant"]
        tasks = [task_cycle[i % len(task_cycle)] for i in range(nenv)]
    elif env_scheme == "class_only_2each":
        task_cycle = ["class_argmax", "class_blobs", "class_quadrant"]
        tasks = [task_cycle[i % len(task_cycle)] for i in range(nenv)]
    elif env_scheme == "random":
        tasks = [random.choice(TASK_TYPES) for _ in range(nenv)]
    else:
        raise ValueError(f"Unknown env_scheme: {env_scheme}")

    for i, task in enumerate(tasks):
        envs.append(
            Environment(
                id=f"env_{i}",
                task_type=task,
                x_size=x_size,
                y_size=y_size,
                ndata=ndata,
                nterms=nterms,
                output_noise=output_noise,
                alpha=alpha,
                K=float(Kistart),
            )
        )
    return envs


# AI_Agent couples a Keras model architecture to an ecological state. Agents learn on
# their current environment, then undergo death, migration, replication, mutation and
# recruitment events according to the selected simulation engine.
class AI_Agent:
    def __init__(
        self,
        id: str,
        environment: Environment,
        x_size: int,
        y_size: int,
        m: int = 3,
        nodes: int = 64,
        activation: str = "relu",
        optimizer: str = "adam",
        epochs_per_K: float = 1.0,
        ctype: str = "producer",
        rmse_mid: float = 1.0,
        inherit_weights: bool = False,
        birth_time: float = 0.0,
    ):
        self.id = id
        self.environment = environment
        self.x_size = x_size
        self.y_size = y_size
        self.m = int(m)
        self.nodes = int(nodes)
        self.activation = activation
        self.optimizer = optimizer
        self.epochs_per_K = float(epochs_per_K)
        self.epochs = int(round(self.epochs_per_K*self.environment.K)) 
        self.type = ctype
        self.prodflag = 0
        self.rmse_mid = float(rmse_mid)
        self.inherit_weights = bool(inherit_weights)
        self.birth_time = float(birth_time)
        self.age = 0.0
        self.learn_events = 0
        self.last_rmse: Optional[float] = None
        self.last_acc: Optional[float] = None
        # Per-epoch classification accuracy recorded during the most recent
        # learning cycle. Rows are completed with FinalAccuracy and
        # FinalMinusAccuracy by _record_learn_event(). Regression tasks are
        # omitted because they do not have a classification accuracy.
        self.last_epoch_accuracy_history: List[Dict[str, object]] = []

        self.model = self.build_model()
        self.environment.nagents += 1
        self.refresh_epochs()

    def build_model(self) -> tf.keras.Model:
        model = tf.keras.Sequential()
        model.add(tf.keras.layers.Input(shape=(self.x_size,)))
        for _ in range(self.m):
            model.add(tf.keras.layers.Dense(self.nodes, activation=self.activation))
        if self.environment.task_type == "regression":
            model.add(tf.keras.layers.Dense(self.y_size, activation="linear"))
            loss = "mse"
        elif self.environment.task_type == "class_quadrant":
            model.add(tf.keras.layers.Dense(self.y_size, activation="sigmoid"))
            loss = "binary_crossentropy"
        else:
            model.add(tf.keras.layers.Dense(self.y_size, activation="softmax"))
            loss = "categorical_crossentropy"
        model.compile(optimizer=self.optimizer, loss=loss, run_eagerly=True)
        return model

    def dispose(self) -> None:
        try:
            if hasattr(self, "model"):
                del self.model
        except Exception:
            pass
        gc.collect()


    def refresh_epochs(self) -> None:
        self.epochs = max(1, int(round(self.epochs_per_K * float(self.environment.K))))

    def update_age(self, t: float) -> None:
        self.age = float(t - self.birth_time)

    def _perf_from_rmse(self) -> float:
        if self.last_rmse is None or not np.isfinite(self.last_rmse):
            return 0.5
        return float(1.0 / (1.0 + np.exp(self.environment.alpha * (self.last_rmse - self.rmse_mid))))

    def learn(self) -> None:
        self.refresh_epochs()
        self.learn_events += 1
        self.last_epoch_accuracy_history = []
        env = self.environment
        Xtr = env.input_matrix_train
        Ytr = env.output_matrix_train
        nepoch = max(1, int(self.epochs))
        task = env.task_type

        # Regression has no classification accuracy in the current output
        # convention, so keep the original behaviour: train the full cycle and
        # evaluate once at the end.
        if task == "regression":
            for _ in range(nepoch):
                self.model.train_on_batch(Xtr, Ytr, return_dict=False)
            Y_pred = self.model(env.input_matrix_test, training=False).numpy()
            B_pred = Y_pred * env.y_std + env.y_mean
            B_raw = env.output_matrix_test_raw
            rmse_orig = float(np.sqrt(np.mean((B_pred - B_raw) ** 2)))
            sigma = max(float(env.output_noise), 1e-12)
            self.last_rmse = rmse_orig / sigma
            self.last_acc = None
            return

        # Classification: evaluate test accuracy after every epoch within this
        # learning cycle. Downstream code averages
        # final_accuracy - accuracy_at_epoch over cycles, agents and repeats.
        final_acc = float("nan")
        for epoch in range(1, nepoch + 1):
            self.model.train_on_batch(Xtr, Ytr, return_dict=False)
            Y_pred = self.model(env.input_matrix_test, training=False).numpy()
            if task == "class_quadrant":
                y_true = env.output_matrix_test
                y_hat = (Y_pred > 0.5).astype(np.float32)
                acc = float(np.mean(y_hat == y_true))
            else:
                y_true = np.argmax(env.output_matrix_test, axis=1)
                y_hat = np.argmax(Y_pred, axis=1)
                acc = float(np.mean(y_true == y_hat))
            final_acc = acc
            self.last_epoch_accuracy_history.append({
                "Agent": self.id,
                "Environment": env.id,
                "Task": task,
                "LearnCycle": int(self.learn_events),
                "Epoch": int(epoch),
                "Accuracy": float(acc),
            })

        self.last_acc = final_acc
        self.last_rmse = 1.0 - final_acc

    def perf_death_prob(self) -> float:
        a = float(self.environment.alpha)
        if a <= 0.0:
            return 0.0
        if self.environment.task_type == "regression":
            rmse = 1.0 if self.last_rmse is None else max(float(self.last_rmse), 0.0)
            return float(np.clip(1.0 - np.exp(-a * rmse), 0.0, 1.0))
        acc = 0.0 if self.last_acc is None else float(np.clip(self.last_acc, 0.0, 1.0))
        return float(np.clip(1.0 - (acc ** a), 0.0, 1.0))

    def die_discrete(self) -> bool:
        p_imm = float(np.clip(imm_effort, 0.0, 1.0))
        return random.random() < p_imm

    def migrate(self, environments: List[Environment]) -> bool:
        new_env = random.choice(environments)
        if new_env is self.environment:
            return False
        self.environment.nagents -= 1
        self.environment = new_env
        self.environment.nagents += 1
        self.refresh_epochs()
        return True

    def replicate_event(self, child_id: str, t: float) -> "AI_Agent":
        child = AI_Agent(
            child_id,
            self.environment,
            self.x_size,
            self.y_size,
            m=self.m,
            nodes=self.nodes,
            activation=self.activation,
            optimizer=self.optimizer,
            epochs_per_K=self.epochs_per_K,
            ctype=self.type,
            rmse_mid=self.rmse_mid,
            inherit_weights=self.inherit_weights,
            birth_time=t,
        )
        if self.inherit_weights:
            try:
                child.model.set_weights(self.model.get_weights())
            except Exception:
                pass
        self.prodflag = 0
        return child

    def mutate_event(self, new_id: str, t: float) -> "AI_Agent":
        new_m = max(1, self.m + random.choice(MUTATION_LAYER_DELTA_CHOICES))
        new_nodes = int(np.clip(self.nodes + random.choice(MUTATION_NODE_DELTA_CHOICES), NODE_MIN, NODE_MAX))
        new_activation = random.choice(ACTIVATION_CHOICES)
        new_optimizer = random.choice(OPTIMIZER_CHOICES)
        new_type = random.choice(["producer", "cheater"])
        return AI_Agent(
            new_id,
            self.environment,
            self.x_size,
            self.y_size,
            m=new_m,
            nodes=new_nodes,
            activation=new_activation,
            optimizer=new_optimizer,
            epochs_per_K=self.epochs_per_K,
            ctype=new_type,
            rmse_mid=self.rmse_mid,
            inherit_weights=self.inherit_weights,
            birth_time=t,
        )

    def recruit_event(self, dK: int, environments: List[Environment]) -> None:
        global Kres

        dK = float(dK)
        if dK <= 0.0:
            self.prodflag = 1
            return

        acquired = 0.0

        # Step 1: use whatever still remains in the reserve
        if Kres > 0.0:
            take_from_reserve = min(float(Kres), dK)
            Kres = max(0.0, float(Kres) - take_from_reserve)
            acquired += take_from_reserve

        # Step 2: if needed, steal the shortfall evenly from the other environments
        shortfall = dK - acquired
        if shortfall > 0.0:
            other_envs = [env for env in environments if env is not self.environment]

            if other_envs:
                steal_per_env = shortfall / float(len(other_envs))
                stolen_total = 0.0

                for env in other_envs:
                    # Prevent negative K values
                    available = max(0.0, float(env.K))
                    stolen = min(steal_per_env, available)
                    env.K = available - stolen
                    stolen_total += stolen

                acquired += stolen_total

        # Increase the recruiting environment by the amount actually acquired
        if acquired > 0.0:
            self.environment.incr(acquired)

        self.prodflag = 1



# Create a compact architecture key for grouping and plotting evolved model designs.
def _architecture_label(agent: "AI_Agent") -> str:
    """Compact, unique label for an agent architecture."""
    return f"L{agent.m}|N{agent.nodes}|{agent.activation}|{agent.optimizer}"


# Summarise the most common architectures in the terminal population.
def compute_architecture_distribution_from_agents(
    agents: List["AI_Agent"],
    top_n: int = ARCHITECTURE_DISTRIBUTION_TOP_N,
) -> pd.DataFrame:
    """Return the top architecture frequencies and proportions.

    Architectures are ordered by descending population proportion, with a
    secondary alphabetical sort for deterministic ordering of ties.  The output
    is cut off at ``top_n`` architectures; by default this is the top 8.
    """
    columns = ["Architecture", "Count", "Proportion"]
    n = int(len(agents))
    if n == 0:
        return pd.DataFrame(columns=columns)

    labels = [_architecture_label(a) for a in agents]
    counts = (
        pd.Series(labels, name="Architecture")
        .value_counts(sort=False)
        .rename_axis("Architecture")
        .reset_index(name="Count")
    )
    counts["Proportion"] = counts["Count"] / float(n)
    counts = counts.sort_values(
        ["Proportion", "Architecture"],
        ascending=[False, True],
        kind="mergesort",
    ).head(int(top_n))
    return counts[columns].reset_index(drop=True)

# Convert the terminal agent population into a row-wise metrics table.
def compute_final_metrics(agents: List[AI_Agent], include_timeage: bool = False) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for ag in agents:
        row = {
            "Agent": ag.id,
            "Environment": ag.environment.id,
            "Task": ag.environment.task_type,
            "TaskGroup": TASK_GROUP.get(ag.environment.task_type, ag.environment.task_type),
            "Type": ag.type,
            "Architecture": _architecture_label(ag),
            "Layers": ag.m,
            "Nodes": ag.nodes,
            "Activation": ag.activation,
            "Optimizer": ag.optimizer,
            "Epochs": ag.epochs,
            "EpochsPerK": ag.epochs_per_K,
            "K": ag.environment.K,
            "LearnEvents": ag.learn_events,
            "RMSE": ag.last_rmse,
            "Accuracy": ag.last_acc,
            "Age": ag.learn_events,
        }
        if include_timeage:
            row["TimeAge"] = ag.age
            row["BirthTime"] = ag.birth_time
        rows.append(row)
    return pd.DataFrame(rows)



# ---- Inference-only multi-task evaluation ----------------------------------------

# Evaluate a trained agent on an arbitrary environment without fitting. This is used
# to quantify cross-task generalisation of evolved architectures.
def evaluate_agent_on_environment(agent, env):
    """
    Run *inference only* of the agent on env.test data and compute metrics
    consistent with AI_Agent.learn().

    Returns a dict with keys:
      Accuracy (float or NaN),
      RMSE (float or NaN),
      EvalOK (bool),
      EvalError (str or None)
    """
    import numpy as np

    # --- locate the keras model on the agent robustly ---
    model = getattr(agent, "model", None)
    if model is None:
        # In case the attribute name differs in some versions
        model = getattr(agent, "nn", None) or getattr(agent, "network", None) or getattr(agent, "net", None)

    if model is None:
        return {"Accuracy": np.nan, "RMSE": np.nan, "EvalOK": False, "EvalError": "No model found on agent"}

    # --- pull test data from environment ---
    if not hasattr(env, "input_matrix_test") or not hasattr(env, "output_matrix_test"):
        return {"Accuracy": np.nan, "RMSE": np.nan, "EvalOK": False, "EvalError": "Environment missing test matrices"}

    Xte = env.input_matrix_test
    Yte = env.output_matrix_test

    # --- shape compatibility checks (avoids silent nonsense / keras shape errors) ---
    try:
        # Best-effort checks; keras shapes can contain None, so compare to actual arrays
        if hasattr(model, "input_shape") and model.input_shape is not None:
            expected_in = model.input_shape[-1]
            if expected_in is not None and Xte.shape[1] != expected_in:
                return {"Accuracy": np.nan, "RMSE": np.nan, "EvalOK": False,
                        "EvalError": f"Input dim mismatch: model expects {expected_in}, env has {Xte.shape[1]}"}
        if hasattr(model, "output_shape") and model.output_shape is not None:
            expected_out = model.output_shape[-1]
            if expected_out is not None and Yte.shape[1] != expected_out:
                return {"Accuracy": np.nan, "RMSE": np.nan, "EvalOK": False,
                        "EvalError": f"Output dim mismatch: model expects {expected_out}, env has {Yte.shape[1]}"}
    except Exception:
        # If shape checking itself fails, just continue; prediction will fail if incompatible.
        pass

    # --- inference ---
    try:
        pred = model.predict(Xte, verbose=0)
    except Exception as e:
        return {"Accuracy": np.nan, "RMSE": np.nan, "EvalOK": False, "EvalError": f"predict() failed: {e}"}

    # --- compute metrics consistent with learn() ---
    try:
        if env.task_type == "regression":
            # Convert normalized predictions back to raw scale
            y_mean = getattr(env, "y_mean", 0.0)
            y_std  = getattr(env, "y_std", 1.0)

            pred_raw = pred * y_std + y_mean

            if hasattr(env, "output_matrix_test_raw"):
                y_raw = env.output_matrix_test_raw
            else:
                # Fallback if raw test output not stored
                y_raw = Yte * y_std + y_mean

            rmse_orig = float(np.sqrt(np.mean((pred_raw - y_raw) ** 2)))
            sigma = max(float(getattr(env, "output_noise", 0.0)), 1e-12)
            rmse = rmse_orig / sigma

            return {"Accuracy": np.nan, "RMSE": rmse, "EvalOK": True, "EvalError": None}

        elif env.task_type == "class_quadrant":
            pred_bin = (pred > 0.5).astype(np.float32)
            acc = float(np.mean(pred_bin == Yte))
            return {"Accuracy": acc, "RMSE": 1.0 - acc, "EvalOK": True, "EvalError": None}

        else:
            # class_argmax / class_blobs: one-hot labels
            acc = float(np.mean(np.argmax(pred, axis=1) == np.argmax(Yte, axis=1)))
            return {"Accuracy": acc, "RMSE": 1.0 - acc, "EvalOK": True, "EvalError": None}

    except Exception as e:
        return {"Accuracy": np.nan, "RMSE": np.nan, "EvalOK": False, "EvalError": f"metric computation failed: {e}"}

# --------------------------------------------------------------------------------
# Cross-environment scoring reuses the same metric conventions as final summaries.
# --------------------------------------------------------------------------------

# Score every agent on every environment and return a long-form multitask metrics table.
def multitask_evaluation(agents, environments):
    """
    Evaluate each trained agent on all environments WITHOUT training,
    by running inference (model.predict) on each environment's test set.

    Returns
    -------
    long_df : pd.DataFrame
        One row per (agent, test_environment) with computed metrics
    agent_summary_df : pd.DataFrame
        One row per agent with MultiTaskAccuracy (mean over non-NaN accuracies)
    """
    import pandas as pd
    import numpy as np

    long_records = []
    summary_records = []

    for a_id, agent in enumerate(agents):
        accs = []
        original_env = agent.environment

        for e_id, env in enumerate(environments):
            try:
                # Temporarily attach environment (keeps any agent code that relies on agent.environment working)
                agent.environment = env

                metrics = evaluate_agent_on_environment(agent, env)

                record = {
                    "Agent": a_id,
                    "TestEnvironment": e_id,
                    "TestTask": getattr(env, "task_type", None),
                    "TestEnvID": getattr(env, "id", None),
                    **metrics,
                }
                long_records.append(record)

                if pd.notna(metrics.get("Accuracy", np.nan)):
                    accs.append(metrics["Accuracy"])

            finally:
                agent.environment = original_env

        mta = float(np.mean(accs)) if accs else float("nan")
        summary_records.append({
            "Agent": a_id,
            "MultiTaskAccuracy": mta,
            "NumTasksWithAccuracy": int(len(accs)),
        })

    return pd.DataFrame(long_records), pd.DataFrame(summary_records)


# Numerical helper for diversity statistics over architecture counts or weights.
def _shannon_entropy_from_counts(counts: np.ndarray) -> float:
    """Shannon entropy of nonnegative counts after normalization (natural log)."""
    c = np.asarray(counts, dtype=float)
    c = c[np.isfinite(c)]
    if c.size == 0:
        return float("nan")
    s = float(c.sum())
    if s <= 0:
        return float("nan")
    p = c / s
    p = p[p > 0]
    return float(-np.sum(p * np.log(p))) if p.size else 0.0


# Compare dominance of the top two architecture-level scores.
def _best_vs_second_ratio(values: pd.Series) -> float:
    v = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    if len(v) < 2:
        return float("nan")
    v = v.sort_values(ascending=False)
    best = float(v.iloc[0])
    second = float(v.iloc[1])
    if second == 0.0:
        return float("inf") if best > 0 else float("nan")
    return float(best / second)


# Convert architecture-level scores into an entropy-style diversity measure.
def _entropy_of_arch_metric(metric_by_arch: pd.Series) -> float:
    """Entropy of a per-architecture nonnegative metric after normalization."""
    w = pd.to_numeric(metric_by_arch, errors="coerce").dropna().astype(float)
    if len(w) == 0:
        return float("nan")
    w = np.maximum(w.values, 0.0)
    return _shannon_entropy_from_counts(w)


# Compute population-level architecture diversity and dominance metrics. When requested,
# the same function also performs inference-only multi-task evaluation.
def compute_architecture_metrics_from_agents(
    agents: List["AI_Agent"],
    environments: Optional[List[Environment]] = None,
    compute_multitask: bool = False,
) -> Dict[str, float]:
    """Compute architecture metrics from the *current* agent population.

    - Accuracy uses agent.last_acc (own environment).
    - MultiTaskAccuracy (if requested) is computed by inference across all environments.

    This is used for non-sweep time series and for sweep summaries (once per run).
    """
    n = int(len(agents))
    if n == 0:
        return {
            "PropMostFreqArch": float("nan"),
            "BestVsSecondAccRatio": float("nan"),
            "BestVsSecondMultiTaskAccRatio": float("nan"),
            "ArchFreqEntropy": float("nan"),
            "ArchAccEntropy": float("nan"),
            "ArchMultiTaskAccEntropy": float("nan"),
        }

    labels = [_architecture_label(a) for a in agents]
    counts = pd.Series(labels).value_counts()

    prop_most_freq = float(counts.iloc[0] / n)
    arch_freq_entropy = float(_shannon_entropy_from_counts(counts.values))

    acc = pd.to_numeric([getattr(a, "last_acc", np.nan) for a in agents], errors="coerce")
    acc_by_arch = pd.DataFrame({"Arch": labels, "Accuracy": acc}).groupby("Arch")["Accuracy"].mean()

    best_vs_second_acc = float(_best_vs_second_ratio(acc_by_arch))
    arch_acc_entropy = float(_entropy_of_arch_metric(acc_by_arch))

    if compute_multitask and environments is not None:
        mta_vals = []
        for agent in agents:
            orig_env = agent.environment
            accs = []
            for env in environments:
                try:
                    agent.environment = env
                    metrics = evaluate_agent_on_environment(agent, env)
                    aval = metrics.get("Accuracy", np.nan)
                    if np.isfinite(aval):
                        accs.append(float(aval))
                finally:
                    agent.environment = orig_env
            mta_vals.append(float(np.mean(accs)) if accs else float("nan"))

        mt_by_arch = pd.DataFrame({"Arch": labels, "MultiTaskAccuracy": pd.to_numeric(mta_vals, errors="coerce")}).groupby("Arch")["MultiTaskAccuracy"].mean()
        best_vs_second_mt = float(_best_vs_second_ratio(mt_by_arch))
        arch_mt_entropy = float(_entropy_of_arch_metric(mt_by_arch))
    else:
        best_vs_second_mt = float("nan")
        arch_mt_entropy = float("nan")

    return {
        "PropMostFreqArch": prop_most_freq,
        "BestVsSecondAccRatio": best_vs_second_acc,
        "BestVsSecondMultiTaskAccRatio": best_vs_second_mt,
        "ArchFreqEntropy": arch_freq_entropy,
        "ArchAccEntropy": arch_acc_entropy,
        "ArchMultiTaskAccEntropy": arch_mt_entropy,
    }


# Produce scalar summaries for a run, robust to extinction or empty outputs.
def summarize_run(final_df: pd.DataFrame) -> Dict[str, object]:
    """Run-level summary.

    TopVsOther is removed and replaced by PropMostFreqArch.

    Multi-task quantities are set to NaN here because `final_df` does not include
    multi-task accuracies; for non-sweep runs and sweeps we compute them from
    the agent objects once per run and overwrite these fields.
    """
    if final_df is None or final_df.empty:
        return {
            "NumAgents": 0,
            "Avg_RMSE": np.nan,
            "Median_RMSE": np.nan,
            "Avg_Accuracy": np.nan,
            "TopArch": None,
            "TopCount": 0,
            "PropMostFreqArch": np.nan,
            "BestVsSecondAccRatio": np.nan,
            "BestVsSecondMultiTaskAccRatio": np.nan,
            "ArchFreqEntropy": np.nan,
            "ArchAccEntropy": np.nan,
            "ArchMultiTaskAccEntropy": np.nan,
        }

    df = final_df.copy()
    df["Arch"] = (
        df[["Layers", "Nodes", "Activation", "Optimizer"]]
        .astype(str)
        .agg("|".join, axis=1)
    )

    counts = df["Arch"].value_counts()
    n = int(len(df))
    acc_by_arch = df.groupby("Arch")["Accuracy"].mean() if "Accuracy" in df else pd.Series(dtype=float)

    return {
        "NumAgents": n,
        "Avg_RMSE": float(np.nanmean(df["RMSE"])) if "RMSE" in df else np.nan,
        "Median_RMSE": float(np.nanmedian(df["RMSE"])) if "RMSE" in df else np.nan,
        "Avg_Accuracy": float(np.nanmean(df["Accuracy"])) if "Accuracy" in df else np.nan,
        "TopArch": str(counts.index[0]),
        "TopCount": int(counts.iloc[0]),
        "PropMostFreqArch": float(counts.iloc[0] / max(n, 1)),
        "BestVsSecondAccRatio": float(_best_vs_second_ratio(acc_by_arch)),
        "BestVsSecondMultiTaskAccRatio": np.nan,
        "ArchFreqEntropy": float(_shannon_entropy_from_counts(counts.values)),
        "ArchAccEntropy": float(_entropy_of_arch_metric(acc_by_arch)),
        "ArchMultiTaskAccEntropy": np.nan,
    }


# Produce the same run summaries stratified by task type and for all tasks combined.
def summarize_by_task(final_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t in TASK_TYPES:
        sub = final_df[final_df["Task"] == t].copy() if (final_df is not None and not final_df.empty) else pd.DataFrame()
        s = summarize_run(sub)
        s.update({"Task": t, "TaskGroup": TASK_GROUP[t]})
        rows.append(s)
    sall = summarize_run(final_df if final_df is not None else pd.DataFrame())
    sall.update({"Task": "all", "TaskGroup": "all"})
    rows.append(sall)
    return pd.DataFrame(rows)


# Minimal survival criterion used to flag successful sweep runs.
def sweep_survival_check(final_df: pd.DataFrame, min_survivors: int = 5) -> bool:
    return final_df is not None and isinstance(final_df, pd.DataFrame) and len(final_df) >= min_survivors


# ---- Plot helpers ----------------------------------------------------------------
# Plot the mean error trajectory against learning-event count.
def _plot_learning_curve(learn_df: pd.DataFrame, prefix: str) -> None:
    if learn_df.empty:
        return
    learn_mean = learn_df.groupby("LearnEvents", as_index=False)["RMSE"].mean()
    plt.figure(figsize=(9, 5.5))
    plt.plot(learn_mean["LearnEvents"], learn_mean["RMSE"], marker="o")
    plt.title("Average RMSE (or 1-accuracy) vs Learning Events")
    plt.xlabel("Learning events")
    plt.ylabel("Average error metric")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{prefix}learn_events_vs_avg_rmse.pdf")
    plt.close()


# Append one learning-cycle summary and any per-epoch classification accuracy rows.
def _record_learn_event(
    learn_log: List[Dict[str, float]],
    epoch_accuracy_log: List[Dict[str, object]],
    ag: AI_Agent,
    time: Optional[float] = None,
) -> None:
    """Record cycle RMSE and per-epoch accuracy-gap rows for one learn()."""
    row = {"LearnEvents": int(ag.learn_events), "RMSE": float(ag.last_rmse)}
    if time is not None:
        row["Time"] = float(time)
    learn_log.append(row)

    if ag.last_acc is None or not np.isfinite(float(ag.last_acc)):
        return
    final_acc = float(ag.last_acc)
    for hist_row in getattr(ag, "last_epoch_accuracy_history", []):
        acc = hist_row.get("Accuracy", np.nan)
        if acc is None or not np.isfinite(float(acc)):
            continue
        out = dict(hist_row)
        out["FinalAccuracy"] = final_acc
        out["FinalMinusAccuracy"] = final_acc - float(acc)
        if time is not None:
            out["Time"] = float(time)
        epoch_accuracy_log.append(out)


# Average final-minus-current accuracy across logged classification epochs.
def _summarise_epoch_accuracy_gap(epoch_accuracy_log: List[Dict[str, object]]) -> pd.DataFrame:
    """Average final accuracy minus epoch accuracy by epoch."""
    if not epoch_accuracy_log:
        return pd.DataFrame(columns=["Epoch", "AvgFinalMinusAccuracy", "N"])
    df = pd.DataFrame(epoch_accuracy_log)
    if df.empty or "Epoch" not in df.columns or "FinalMinusAccuracy" not in df.columns:
        return pd.DataFrame(columns=["Epoch", "AvgFinalMinusAccuracy", "N"])
    df["Epoch"] = pd.to_numeric(df["Epoch"], errors="coerce")
    df["FinalMinusAccuracy"] = pd.to_numeric(df["FinalMinusAccuracy"], errors="coerce")
    df = df.dropna(subset=["Epoch", "FinalMinusAccuracy"])
    if df.empty:
        return pd.DataFrame(columns=["Epoch", "AvgFinalMinusAccuracy", "N"])
    out = (df.groupby("Epoch", as_index=False)
             .agg(AvgFinalMinusAccuracy=("FinalMinusAccuracy", "mean"),
                  N=("FinalMinusAccuracy", "count"))
             .sort_values("Epoch"))
    out["Epoch"] = out["Epoch"].astype(int)
    return out


# Plot how quickly within-cycle classification accuracy approaches final accuracy.
def _plot_final_minus_accuracy_by_epoch(gap_df: pd.DataFrame, filename: str, title_prefix: str = "") -> None:
    if gap_df is None or gap_df.empty or "Epoch" not in gap_df.columns or "AvgFinalMinusAccuracy" not in gap_df.columns:
        return
    data = gap_df[["Epoch", "AvgFinalMinusAccuracy"]].dropna().sort_values("Epoch")
    if data.empty:
        return
    plt.figure(figsize=(9, 5.5))
    plt.plot(data["Epoch"], data["AvgFinalMinusAccuracy"], marker="o")
    plt.title(f"{title_prefix}Final accuracy minus accuracy at epoch")
    plt.xlabel("Epoch within learning cycle")
    plt.ylabel("Average final accuracy - accuracy at epoch")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


# Plot environment-specific population sizes over simulation time.
def _plot_population_time(time_trend: List[float], env_population_trend: Dict[str, List[int]], prefix: str) -> None:
    plt.figure(figsize=(12, 6))
    for env_id, trend in env_population_trend.items():
        plt.plot(time_trend, trend, label=env_id)
    plt.title("Population Trend per Environment")
    plt.xlabel("Time")
    plt.ylabel("Number of agents")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{prefix}population_trend.pdf")
    plt.close()


# Plot environment-specific carrying capacities over simulation time.
def _plot_capacity_time(time_trend: List[float], env_K_trend: Dict[str, List[float]], prefix: str) -> None:
    plt.figure(figsize=(12, 6))
    for env_id, trend in env_K_trend.items():
        plt.plot(time_trend, trend, label=env_id)
    plt.title("Carrying Capacity K per Environment")
    plt.xlabel("Time")
    plt.ylabel("K")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{prefix}carrying_capacity_t.pdf")
    plt.close()


# Plot terminal error/1-accuracy distribution across surviving agents.
def _plot_accuracy_hist(df: pd.DataFrame, prefix: str) -> None:
    if df is None or df.empty:
        return
    plt.figure(figsize=(8, 5))
    plt.hist(df["RMSE"].dropna(), bins=20)
    plt.title("Distribution of final error metric")
    plt.xlabel("RMSE (regression) or 1-accuracy (classification)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{prefix}accuracy_distr.pdf")
    plt.close()



# Plot the ranked frequency distribution of terminal architectures.
def _plot_architecture_distribution(arch_dist: pd.DataFrame, prefix: str, top_n: int = ARCHITECTURE_DISTRIBUTION_TOP_N) -> None:
    """Plot the top architecture proportions in descending order."""
    if arch_dist is None or arch_dist.empty:
        return

    data = arch_dist.head(int(top_n)).copy()
    if data.empty:
        return

    plt.figure(figsize=(12, 6))
    plt.bar(data["Architecture"], data["Proportion"])
    plt.title(f"Architecture distribution: top {min(int(top_n), len(data))}")
    plt.xlabel("Architecture (layers|nodes|activation|optimizer)")
    plt.ylabel("Proportion of agents")
    plt.xticks(rotation=70, ha="right")
    plt.ylim(0.0, max(1.0, float(data["Proportion"].max()) * 1.10))
    plt.tight_layout()
    plt.savefig(f"{prefix}architecture_distribution_top{int(top_n)}.pdf")
    plt.close()


# Generic helper for one-dimensional time-course diagnostic plots.
def _plot_time_metric(time_trend: List[float], values: List[float], title: str, ylabel: str, filename: str) -> None:
    if not time_trend or not values:
        return
    n = min(len(time_trend), len(values))
    if n <= 0:
        return
    plt.figure(figsize=(9, 5.5))
    plt.plot(time_trend[:n], values[:n])
    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


# ---- Simulation engines -----------------------------------------------------------
# Legacy discrete-time simulation engine. Each iteration applies learning and ecological
# updates in fixed steps, then records summary diagnostics.
def simulate_agents(
    output_noise: float,
    nterms: int,
    n: int,
    x_size: int,
    y_size: int,
    r0: float,
    dK: int,
    mutation_rate: float,
    migration_rate: float,
    recruit_prob: float,
    iterations: int,
    K0: float,
    Kistart: float,
    alpha: float,
    ndata: int,
    epochs_per_K: float,
    nenv: int,
    fitcost0: float,
    imm_effort0: float,
    rmse_mid: float,
    make_plots: bool,
    output_prefix: str,
    inherit_weights: bool,
    random_initial_architecture: bool = False,
    init_layer_max: int = INIT_LAYER_MAX_DEFAULT,
    env_scheme: str = "balanced_2each",
    write_outputs: bool = True,
) -> Tuple[List[Environment], List[AI_Agent], pd.DataFrame]:
    global Kres, fitcost, imm_effort
    fitcost = float(fitcost0)
    imm_effort = float(imm_effort0)
    min_total_initial_K = float(nenv) * float(Kistart)
    if float(K0) < min_total_initial_K:
        raise ValueError(f"K0 must be at least nenv*Kistart (= {min_total_initial_K:g}); got {K0:g}")
    Kres = float(K0) - min_total_initial_K
    t = 0.0
    if not np.isfinite(float(recruit_prob)) or float(recruit_prob) < 0.0 or float(recruit_prob) > 1.0:
        raise ValueError(f"recruit_prob must be a finite probability in [0, 1], got {recruit_prob}")

    environments = make_environments(
        nenv=nenv,
        output_noise=output_noise,
        nterms=nterms,
        ndata=ndata,
        x_size=x_size,
        y_size=y_size,
        alpha=alpha,
        Kistart=Kistart,
        env_scheme=env_scheme,
    )
    # Initial condition: optionally randomise architecture, while using the
    # epochs_per_K parameter for agent training intensity (fixed and random IC).
    init_epochs_per_K = float(epochs_per_K)
    agents: List[AI_Agent] = []
    for i in range(n):
        arch = sample_initial_architecture(
            bool(random_initial_architecture),
            init_layer_max=int(init_layer_max),
        )
        agents.append(
            AI_Agent(
                f"agent_{i}",
                random.choice(environments),
                x_size,
                y_size,
                m=int(arch["m"]),
                nodes=int(arch["nodes"]),
                activation=str(arch["activation"]),
                optimizer=str(arch["optimizer"]),
                epochs_per_K=init_epochs_per_K,
                rmse_mid=rmse_mid,
                inherit_weights=inherit_weights,
                birth_time=t,
            )
        )

    learn_log: List[Dict[str, float]] = []
    epoch_accuracy_log: List[Dict[str, object]] = []
    for ag in agents[:]:
        ag.learn()
        _record_learn_event(learn_log, epoch_accuracy_log, ag)
        if random.random() < ag.perf_death_prob():
            ag.environment.nagents -= 1
            ag.dispose()
            agents.remove(ag)

    uid = n
    env_population_trend = {env.id: [] for env in environments}
    env_K_trend = {env.id: [] for env in environments}
    time_trend: List[float] = []

    compute_arch_metrics_time = bool(make_plots or write_outputs)
    arch_metric_trends: Dict[str, List[float]] = {
        "PropMostFreqArch": [],
        "BestVsSecondAccRatio": [],
        "BestVsSecondMultiTaskAccRatio": [],
        "ArchFreqEntropy": [],
        "ArchAccEntropy": [],
        "ArchMultiTaskAccEntropy": [],
    }
    _last_mt_ratio = float("nan")
    _last_mt_entropy = float("nan")

    for step in range(iterations):
        env_counts = {env.id: 0 for env in environments}
        for ag in agents:
            env_counts[ag.environment.id] += 1
        for env in environments:
            env_population_trend[env.id].append(env_counts[env.id])
            env_K_trend[env.id].append(env.K)
        time_trend.append(float(step))

        if compute_arch_metrics_time:
            m = compute_architecture_metrics_from_agents(agents, environments, compute_multitask=False)
            if step % int(MULTITASK_METRIC_EVERY) == 0:
                mt = compute_architecture_metrics_from_agents(agents, environments, compute_multitask=True)
                _last_mt_ratio = float(mt.get("BestVsSecondMultiTaskAccRatio", np.nan))
                _last_mt_entropy = float(mt.get("ArchMultiTaskAccEntropy", np.nan))
            m["BestVsSecondMultiTaskAccRatio"] = _last_mt_ratio
            m["ArchMultiTaskAccEntropy"] = _last_mt_entropy
            for k in arch_metric_trends:
                arch_metric_trends[k].append(float(m.get(k, np.nan)))

        for ag in agents[:]:
            if ag not in agents:
                continue
            if ag.die_discrete():
                ag.environment.nagents -= 1
                ag.dispose()
                agents.remove(ag)
                continue

            if random.random() < migration_rate:
                if ag.migrate(environments):
                    if random.random() < recruit_prob:
                        ag.recruit_event(dK, environments)
                    ag.refresh_epochs()
                    ag.learn()
                    _record_learn_event(learn_log, epoch_accuracy_log, ag)
                    if random.random() < ag.perf_death_prob():
                        ag.environment.nagents -= 1
                        ag.dispose()
                        agents.remove(ag)
                        continue

            K_eff = max(float(ag.environment.K), 1e-9)
            base = max(0.0, float(r0) * (1.0 - float(ag.environment.nagents) / K_eff))
            rep_prob = min(1.0, max(0.0, base * ag._perf_from_rmse() * (1.0 - ag.prodflag * fitcost)))
            if random.random() < rep_prob:
                uid += 1
                child = ag.replicate_event(f"{ag.id}_r{uid}", float(step + 1))
                child.learn()
                _record_learn_event(learn_log, epoch_accuracy_log, child)
                if random.random() < child.perf_death_prob():
                    child.environment.nagents -= 1
                    child.dispose()
                else:
                    agents.append(child)

            if random.random() < mutation_rate and ag in agents:
                uid += 1
                ag.environment.nagents -= 1
                ag.dispose()
                agents.remove(ag)
                new_ag = ag.mutate_event(f"{ag.id}_m{uid}", float(step + 1))
                new_ag.learn()
                _record_learn_event(learn_log, epoch_accuracy_log, new_ag)
                if random.random() < new_ag.perf_death_prob():
                    new_ag.environment.nagents -= 1
                    new_ag.dispose()
                else:
                    agents.append(new_ag)

        gc.collect()

    df = compute_final_metrics(agents, include_timeage=True)
    
        # ------------------------------------------------------------------
    # Multitask evaluation (inference-only, no further training)
    # ------------------------------------------------------------------
    long_df, agent_summary_df = multitask_evaluation(agents, environments)
    
    long_df.to_csv(
        f"{output_prefix}_multitask_eval_long.csv",
        index=False
    )
    
    agent_summary_df.to_csv(
        f"{output_prefix}_multitask_agent_summary.csv",
        index=False
    )
    
    if write_outputs:
        prefix = (output_prefix + "__") if output_prefix else ""
        pd.DataFrame(env_population_trend, index=time_trend).to_csv(f"{prefix}population_trend_per_environment.csv", index_label="Time")
        pd.DataFrame(env_K_trend, index=time_trend).to_csv(f"{prefix}carrying_capacity_per_environment.csv", index_label="Time")
        if compute_arch_metrics_time:
            pd.DataFrame(arch_metric_trends, index=time_trend).to_csv(
                f"{prefix}architecture_metrics_over_time.csv", index_label="Time"
            )
        if learn_log:
            learn_df = pd.DataFrame(learn_log)
            learn_df.to_csv(f"{prefix}learn_rmse_history.csv", index=False)
            learn_df.groupby("LearnEvents", as_index=False)["RMSE"].mean().to_csv(f"{prefix}learn_events_vs_avg_rmse.csv", index=False)
            if make_plots:
                _plot_learning_curve(learn_df, prefix)
        if epoch_accuracy_log:
            epoch_acc_df = pd.DataFrame(epoch_accuracy_log)
            epoch_acc_df.to_csv(f"{prefix}learn_epoch_accuracy_history.csv", index=False)
            gap_df = _summarise_epoch_accuracy_gap(epoch_accuracy_log)
            gap_df.to_csv(f"{prefix}epoch_vs_avg_final_minus_accuracy.csv", index=False)
            if make_plots:
                _plot_final_minus_accuracy_by_epoch(gap_df, f"{prefix}final_minus_accuracy_by_epoch.pdf")
        df.to_csv(f"{prefix}final_agent_metrics.csv", index=False)
        arch_dist_df = compute_architecture_distribution_from_agents(agents, top_n=ARCHITECTURE_DISTRIBUTION_TOP_N)
        arch_dist_df.to_csv(f"{prefix}architecture_distribution_top8.csv", index=False)
        if make_plots:
            _plot_architecture_distribution(arch_dist_df, prefix, top_n=ARCHITECTURE_DISTRIBUTION_TOP_N)
            _plot_population_time(time_trend, env_population_trend, prefix)
            _plot_capacity_time(time_trend, env_K_trend, prefix)
            _plot_accuracy_hist(df, prefix)
            if compute_arch_metrics_time:
                _plot_time_metric(time_trend, arch_metric_trends["PropMostFreqArch"],
                                 "Proportion of Most Frequent Architecture",
                                 "Proportion", f"{prefix}prop_most_frequent_arch_t.pdf")
                _plot_time_metric(time_trend, arch_metric_trends["BestVsSecondAccRatio"],
                                 "Best/Second Accuracy Ratio (per-arch mean)",
                                 "Ratio", f"{prefix}best_vs_second_accuracy_ratio_t.pdf")
                _plot_time_metric(time_trend, arch_metric_trends["BestVsSecondMultiTaskAccRatio"],
                                 "Best/Second Multi-task Accuracy Ratio (per-arch mean)",
                                 "Ratio", f"{prefix}best_vs_second_multitask_accuracy_ratio_t.pdf")
                _plot_time_metric(time_trend, arch_metric_trends["ArchFreqEntropy"],
                                 "Architecture Frequency Entropy",
                                 "Entropy", f"{prefix}arch_frequency_entropy_t.pdf")
                _plot_time_metric(time_trend, arch_metric_trends["ArchAccEntropy"],
                                 "Architecture Accuracy Entropy",
                                 "Entropy", f"{prefix}arch_accuracy_entropy_t.pdf")
                _plot_time_metric(time_trend, arch_metric_trends["ArchMultiTaskAccEntropy"],
                                 "Architecture Multi-task Accuracy Entropy",
                                 "Entropy", f"{prefix}arch_multitask_accuracy_entropy_t.pdf")
    return environments, agents, df


# Gillespie stochastic simulation algorithm (SSA) engine. Events occur in continuous
# time with rates determined by agent performance, mutation, migration and recruitment.
def simulate_agents_gillespie(
    output_noise: float,
    nterms: int,
    n: int,
    x_size: int,
    y_size: int,
    r0: float,
    dK: int,
    mutation_rate: float,
    migration_rate: float,
    recruit_prob: float,
    tmax: float,
    K0: float,
    Kistart: float,
    alpha: float,
    ndata: int,
    epochs_per_K: float,
    nenv: int,
    fitcost0: float,
    imm_effort0: float,
    rmse_mid: float,
    sample_dt: float,
    make_plots: bool,
    output_prefix: str,
    inherit_weights: bool,
    random_initial_architecture: bool = False,
    init_layer_max: int = INIT_LAYER_MAX_DEFAULT,
    env_scheme: str = "balanced_2each",
    write_outputs: bool = True,
) -> Tuple[List[Environment], List[AI_Agent], pd.DataFrame]:
    global Kres, fitcost, imm_effort
    fitcost = float(fitcost0)
    imm_effort = float(imm_effort0)
    min_total_initial_K = float(nenv) * float(Kistart)
    if float(K0) < min_total_initial_K:
        raise ValueError(f"K0 must be at least nenv*Kistart (= {min_total_initial_K:g}); got {K0:g}")
    Kres = float(K0) - min_total_initial_K
    if not np.isfinite(float(recruit_prob)) or float(recruit_prob) < 0.0 or float(recruit_prob) > 1.0:
        raise ValueError(f"recruit_prob must be a finite probability in [0, 1], got {recruit_prob}")

    environments = make_environments(
        nenv=nenv,
        output_noise=output_noise,
        nterms=nterms,
        ndata=ndata,
        x_size=x_size,
        y_size=y_size,
        alpha=alpha,
        Kistart=Kistart,
        env_scheme=env_scheme,
    )

    mu_rate = float(mutation_rate)
    mig_rate = float(migration_rate)
    recruit_prob = float(recruit_prob)
    imm_rate = float(imm_effort0)

    for name, val in {
            "mutation_rate": mu_rate,
            "migration_rate": mig_rate,
            "imm_effort0": imm_rate,
            }.items():
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be a finite nonnegative CTMC rate, got {val}")
    if not np.isfinite(recruit_prob) or recruit_prob < 0.0 or recruit_prob > 1.0:
        raise ValueError(f"recruit_prob must be a finite probability in [0, 1], got {recruit_prob}")

    t = 0.0
    next_sample = 0.0
    # Initial condition: optionally randomise architecture, while using the
    # epochs_per_K parameter for agent training intensity (fixed and random IC).
    init_epochs_per_K = float(epochs_per_K)
    agents: List[AI_Agent] = []
    for i in range(n):
        arch = sample_initial_architecture(
            bool(random_initial_architecture),
            init_layer_max=int(init_layer_max),
        )
        agents.append(
            AI_Agent(
                f"agent_{i}",
                random.choice(environments),
                x_size,
                y_size,
                m=int(arch["m"]),
                nodes=int(arch["nodes"]),
                activation=str(arch["activation"]),
                optimizer=str(arch["optimizer"]),
                epochs_per_K=init_epochs_per_K,
                rmse_mid=rmse_mid,
                inherit_weights=inherit_weights,
                birth_time=t,
            )
        )

    learn_log: List[Dict[str, float]] = []
    epoch_accuracy_log: List[Dict[str, object]] = []
    for ag in agents[:]:
        ag.learn()
        _record_learn_event(learn_log, epoch_accuracy_log, ag, time=float(t))
        if random.random() < ag.perf_death_prob():
            ag.environment.nagents -= 1
            ag.dispose()
            agents.remove(ag)

    env_population_trend = {env.id: [] for env in environments}
    env_K_trend = {env.id: [] for env in environments}
    time_trend: List[float] = []

    compute_arch_metrics_time = bool(make_plots or write_outputs)
    arch_metric_trends: Dict[str, List[float]] = {
        "PropMostFreqArch": [],
        "BestVsSecondAccRatio": [],
        "BestVsSecondMultiTaskAccRatio": [],
        "ArchFreqEntropy": [],
        "ArchAccEntropy": [],
        "ArchMultiTaskAccEntropy": [],
    }
    _last_mt_ratio = float("nan")
    _last_mt_entropy = float("nan")
    _sample_count = 0
    uid = n
    event_count = 0

    def sample_state(sample_time: float) -> None:
        time_trend.append(sample_time)
        env_counts = {env.id: 0 for env in environments}
        for a in agents:
            env_counts[a.environment.id] += 1
        for env in environments:
            env_population_trend[env.id].append(env_counts[env.id])
            env_K_trend[env.id].append(env.K)


        nonlocal _sample_count, _last_mt_ratio, _last_mt_entropy
        if compute_arch_metrics_time:
            m = compute_architecture_metrics_from_agents(agents, environments, compute_multitask=False)
            if _sample_count % int(MULTITASK_METRIC_EVERY) == 0:
                mt = compute_architecture_metrics_from_agents(agents, environments, compute_multitask=True)
                _last_mt_ratio = float(mt.get("BestVsSecondMultiTaskAccRatio", np.nan))
                _last_mt_entropy = float(mt.get("ArchMultiTaskAccEntropy", np.nan))
            m["BestVsSecondMultiTaskAccRatio"] = _last_mt_ratio
            m["ArchMultiTaskAccEntropy"] = _last_mt_entropy
            for k in arch_metric_trends:
                arch_metric_trends[k].append(float(m.get(k, np.nan)))
        _sample_count += 1

    sample_state(next_sample)
    next_sample += float(sample_dt)

    while t < tmax and len(agents) > 0:
        props: List[float] = []
        events: List[Tuple[str, int]] = []
        for idx_ag, ag in enumerate(agents):
            ag.update_age(t)
            if imm_rate > 0:
                props.append(imm_rate)
                events.append(("death", idx_ag))

            K_eff = max(float(ag.environment.K), 1e-9)
            base_rate = max(0.0, float(r0) * (1.0 - float(ag.environment.nagents) / K_eff))
            lam_rep = base_rate * ag._perf_from_rmse() * (1.0 - ag.prodflag * fitcost)
            if lam_rep > 0:
                props.append(lam_rep)
                events.append(("replicate", idx_ag))

            if mu_rate > 0:
                props.append(mu_rate)
                events.append(("mutate", idx_ag))
            if mig_rate > 0:
                props.append(mig_rate)
                events.append(("migrate", idx_ag))

        a0 = float(sum(props))
        if not np.isfinite(a0) or a0 <= 0:
            break

        dt = -math.log(max(random.random(), 1e-12)) / a0
        t += dt
        while next_sample <= min(t, tmax + 1e-12):
            sample_state(next_sample)
            next_sample += float(sample_dt)

        r = random.random() * a0
        cum = 0.0
        chosen = events[-1]
        for pval, ev in zip(props, events):
            cum += pval
            if r <= cum:
                chosen = ev
                break

        ev_type, idx_ag = chosen
        if idx_ag >= len(agents):
            continue
        ag = agents[idx_ag]
        ag.update_age(t)
        event_count += 1

        if ev_type == "death":
            ag.environment.nagents -= 1
            ag.dispose()
            agents.pop(idx_ag)

        elif ev_type == "replicate":
            uid += 1
            child = ag.replicate_event(f"{ag.id}_r{uid}", t)
            child.learn()
            _record_learn_event(learn_log, epoch_accuracy_log, child, time=float(t))
            if random.random() < child.perf_death_prob():
                child.environment.nagents -= 1
                child.dispose()
            else:
                agents.append(child)

        elif ev_type == "mutate":
            uid += 1
            ag.environment.nagents -= 1
            ag.dispose()
            agents.pop(idx_ag)
            new_ag = ag.mutate_event(f"{ag.id}_m{uid}", t)
            new_ag.learn()
            _record_learn_event(learn_log, epoch_accuracy_log, new_ag, time=float(t))
            if random.random() < new_ag.perf_death_prob():
                new_ag.environment.nagents -= 1
                new_ag.dispose()
            else:
                agents.append(new_ag)

        elif ev_type == "migrate":
            if ag.migrate(environments):
                if random.random() < recruit_prob:
                    ag.recruit_event(dK, environments)
                ag.refresh_epochs()
                ag.learn()
                _record_learn_event(learn_log, epoch_accuracy_log, ag, time=float(t))
                if random.random() < ag.perf_death_prob():
                    ag.environment.nagents -= 1
                    ag.dispose()
                    agents.pop(idx_ag)

        if (event_count % 500) == 0:
            gc.collect()

    while next_sample <= tmax + 1e-12:
        sample_state(next_sample)
        next_sample += float(sample_dt)

    df = compute_final_metrics(agents, include_timeage=True)
    
        # ------------------------------------------------------------------
    # Multitask evaluation (inference-only, no further training)
    # ------------------------------------------------------------------
    long_df, agent_summary_df = multitask_evaluation(agents, environments)
    
    long_df.to_csv(
        f"{output_prefix}_multitask_eval_long.csv",
        index=False
    )
    
    agent_summary_df.to_csv(
        f"{output_prefix}_multitask_agent_summary.csv",
        index=False
    )
    
    if write_outputs:
        prefix = (output_prefix + "__") if output_prefix else ""
        pd.DataFrame(env_population_trend, index=time_trend).to_csv(f"{prefix}population_trend_per_environment.csv", index_label="Time")
        pd.DataFrame(env_K_trend, index=time_trend).to_csv(f"{prefix}carrying_capacity_per_environment.csv", index_label="Time")
        if compute_arch_metrics_time:
            pd.DataFrame(arch_metric_trends, index=time_trend).to_csv(
                f"{prefix}architecture_metrics_over_time.csv", index_label="Time"
            )
        if learn_log:
            learn_df = pd.DataFrame(learn_log)
            learn_df.to_csv(f"{prefix}learn_rmse_history.csv", index=False)
            learn_df.groupby("LearnEvents", as_index=False)["RMSE"].mean().to_csv(f"{prefix}learn_events_vs_avg_rmse.csv", index=False)
            if make_plots:
                _plot_learning_curve(learn_df, prefix)
        if epoch_accuracy_log:
            epoch_acc_df = pd.DataFrame(epoch_accuracy_log)
            epoch_acc_df.to_csv(f"{prefix}learn_epoch_accuracy_history.csv", index=False)
            gap_df = _summarise_epoch_accuracy_gap(epoch_accuracy_log)
            gap_df.to_csv(f"{prefix}epoch_vs_avg_final_minus_accuracy.csv", index=False)
            if make_plots:
                _plot_final_minus_accuracy_by_epoch(gap_df, f"{prefix}final_minus_accuracy_by_epoch.pdf")
        df.to_csv(f"{prefix}final_agent_metrics.csv", index=False)
        arch_dist_df = compute_architecture_distribution_from_agents(agents, top_n=ARCHITECTURE_DISTRIBUTION_TOP_N)
        arch_dist_df.to_csv(f"{prefix}architecture_distribution_top8.csv", index=False)
        if make_plots:
            _plot_architecture_distribution(arch_dist_df, prefix, top_n=ARCHITECTURE_DISTRIBUTION_TOP_N)
            _plot_population_time(time_trend, env_population_trend, prefix)
            _plot_capacity_time(time_trend, env_K_trend, prefix)
            _plot_accuracy_hist(df, prefix)
            if compute_arch_metrics_time:
                _plot_time_metric(time_trend, arch_metric_trends["PropMostFreqArch"],
                                 "Proportion of Most Frequent Architecture",
                                 "Proportion", f"{prefix}prop_most_frequent_arch_t.pdf")
                _plot_time_metric(time_trend, arch_metric_trends["BestVsSecondAccRatio"],
                                 "Best/Second Accuracy Ratio (per-arch mean)",
                                 "Ratio", f"{prefix}best_vs_second_accuracy_ratio_t.pdf")
                _plot_time_metric(time_trend, arch_metric_trends["BestVsSecondMultiTaskAccRatio"],
                                 "Best/Second Multi-task Accuracy Ratio (per-arch mean)",
                                 "Ratio", f"{prefix}best_vs_second_multitask_accuracy_ratio_t.pdf")
                _plot_time_metric(time_trend, arch_metric_trends["ArchFreqEntropy"],
                                 "Architecture Frequency Entropy",
                                 "Entropy", f"{prefix}arch_frequency_entropy_t.pdf")
                _plot_time_metric(time_trend, arch_metric_trends["ArchAccEntropy"],
                                 "Architecture Accuracy Entropy",
                                 "Entropy", f"{prefix}arch_accuracy_entropy_t.pdf")
                _plot_time_metric(time_trend, arch_metric_trends["ArchMultiTaskAccEntropy"],
                                 "Architecture Multi-task Accuracy Entropy",
                                 "Entropy", f"{prefix}arch_multitask_accuracy_entropy_t.pdf")
    return environments, agents, df


# ---- Sweep ----------------------------------------------------------------------
# Execute a two-parameter sweep and return one summary row per grid point/repeat.
def run_parameter_sweep(
    sweep_x: str,
    sweep_y: str,
    x_list: List[float],
    y_list: List[float],
    base_args: argparse.Namespace,
    repeats: int = 1,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for rep in range(int(repeats)):
        for xv in x_list:
            for yv in y_list:
                params = vars(base_args).copy()
                params[sweep_x] = xv
                params[sweep_y] = yv
                outprefix = f"sweep_{sweep_x}_{xv:g}_{sweep_y}_{yv:g}_rep{rep}"
                rmse_mid = _resolve_rmse_mid(float(params["alpha"]), params.get("rmse_mid"))
                tmax = _resolve_tmax(params.get("tmax"), int(params["iterations"]))
                kwargs = dict(
                    output_noise=float(params["output_noise"]),
                    nterms=int(params["nterms"]),
                    n=int(params["n_agents"]),
                    x_size=int(params["x_size"]),
                    y_size=int(params["y_size"]),
                    r0=float(params["r0"]),
                    dK=int(params["dK"]),
                    mutation_rate=float(params["mutation_rate"]),
                    migration_rate=float(params["migration_rate"]),
                    recruit_prob=float(params["recruit_prob"]),
                    K0=float(params["K0"]),
                    Kistart=float(params["Kistart"]),
                    alpha=float(params["alpha"]),
                    ndata=int(params["ndata"]),
                    epochs_per_K=float(params["epochs_per_K"]),
                    nenv=int(params["nenv"]),
                    fitcost0=float(params["fitcost0"]),
                    imm_effort0=float(params["imm_effort0"]),
                    rmse_mid=float(rmse_mid),
                    make_plots=False,
                    output_prefix=outprefix,
                    inherit_weights=bool(params["inherit_weights"]),
                    random_initial_architecture=bool(params.get("random_initial_architecture", False)),
                    init_layer_max=int(params.get("init_layer_max", 8)),
                    env_scheme=params["env_scheme"],
                    write_outputs=False,
                )
                if params.get("gillespie", True):
                    envs, agents, final_df = simulate_agents_gillespie(tmax=float(tmax), sample_dt=float(params["sample_dt"]), **kwargs)
                else:
                    envs, agents, final_df = simulate_agents(iterations=int(params["iterations"]), **kwargs)
                summ = summarize_run(final_df)
                mt = compute_architecture_metrics_from_agents(agents, envs, compute_multitask=True)
                summ.update({
                    "BestVsSecondMultiTaskAccRatio": mt.get("BestVsSecondMultiTaskAccRatio", np.nan),
                    "ArchMultiTaskAccEntropy": mt.get("ArchMultiTaskAccEntropy", np.nan),
                })
                summ.update({
                    sweep_x: xv,
                    sweep_y: yv,
                    "Repeat": rep,
                    "Survived": int(sweep_survival_check(final_df)),
                })
                rows.append(summ)

    out = pd.DataFrame(rows)
    out.to_csv("sweep_summary.csv", index=False)
    if not out.empty:
        pivot = out.groupby([sweep_y, sweep_x], as_index=False)["Avg_RMSE"].mean().pivot(index=sweep_y, columns=sweep_x, values="Avg_RMSE")
        pivot.to_csv("heatmap_accuracy_table.csv")
        plt.figure(figsize=(8, 6))
        sns.heatmap(pivot, cmap="viridis")
        plt.title("Average final error metric")
        plt.tight_layout()
        plt.savefig("heatmap_accuracy.pdf")
        plt.close()
    return out


# ---- CLI ------------------------------------------------------------------------
# Define the command-line interface and bind CLI defaults to CONFIG.
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AI cancer-agents simulation (clean revised version)")
    p.add_argument("--gillespie", action="store_true", default=CONFIG["gillespie"])
    p.add_argument("--no-gillespie", action="store_false", dest="gillespie")

    p.add_argument("--alpha", type=float, default=CONFIG["alpha"])
    p.add_argument("--mutation-rate", type=float, default=CONFIG["mutation_rate"])
    p.add_argument("--migration-rate", type=float, default=CONFIG["migration_rate"])
    p.add_argument("--recruit-prob", type=float, default=CONFIG["recruit_prob"])
    p.add_argument("--r0", type=float, default=CONFIG["r0"])
    p.add_argument("--K0", type=float, default=CONFIG["K0"], help="Total carrying capacity budget; reserve is K0 - nenv*Kistart")
    p.add_argument("--Kistart", type=float, default=CONFIG["Kistart"], help="Initial K assigned to each environment")
    p.add_argument("--dK", type=int, default=CONFIG["dK"])
    p.add_argument("--fitcost0", type=float, default=CONFIG["fitcost0"])
    p.add_argument("--imm-effort0", type=float, default=CONFIG["imm_effort0"])

    p.add_argument("--n-agents", type=int, default=CONFIG["n_agents"])
    p.add_argument("--nenv", type=int, default=CONFIG["nenv"])
    p.add_argument("--env-type", type=str, default=CONFIG["env_type"], choices=ENV_TYPE_CHOICES)
    p.add_argument("--env-scheme", type=str, default=None)
    p.add_argument("--x-size", type=int, default=CONFIG["x_size"])
    p.add_argument("--y-size", type=int, default=CONFIG["y_size"])
    p.add_argument("--ndata", type=int, default=CONFIG["ndata"])
    p.add_argument("--nterms", type=int, default=CONFIG["nterms"])
    p.add_argument("--output-noise", type=float, default=CONFIG["output_noise"])

    p.add_argument("--epochs-per-K", type=float, default=CONFIG["epochs_per_K"], help="Agents train for epochs_per_K * environment.K epochs")

    p.add_argument("--random-initial-architecture", action="store_true",
                   default=CONFIG.get("random_initial_architecture", False),
                   help="If set, initial agents start with random layers/nodes/activation/optimizer drawn from the same option sets used by mutations")
    p.add_argument("--fixed-initial-architecture", action="store_false",
                   dest="random_initial_architecture",
                   help="Force deterministic initial architecture (default)")

    p.add_argument("--init-layer-max", type=int, default=CONFIG.get("init_layer_max", INIT_LAYER_MAX_DEFAULT),
                   help="Upper bound for number of hidden layers when using --random-initial-architecture")

    p.add_argument("--iterations", type=int, default=CONFIG["iterations"])
    p.add_argument("--tmax", type=float, default=CONFIG["tmax"])
    p.add_argument("--sample-dt", type=float, default=CONFIG["sample_dt"])

    p.add_argument("--rmse-mid", type=float, default=CONFIG["rmse_mid"])

    p.add_argument("--inherit-weights", action="store_true", default=CONFIG["inherit_weights"])
    p.add_argument("--no-inherit-weights", action="store_false", dest="inherit_weights")
    p.add_argument("--output-prefix", type=str, default=CONFIG["output_prefix"])
    p.add_argument("--no-plots", action="store_true", default=CONFIG["no_plots"])
    p.add_argument("--seed", type=int, default=CONFIG["seed"])
    p.add_argument("--run-repeats", type=int, default=CONFIG["run_repeats"],
                   help="Number of independent repeats to run and average when --sweep is not set")

    p.add_argument("--sweep", action="store_true", default=CONFIG["sweep"])
    p.add_argument("--sweep-x", type=str, default=CONFIG["sweep_x"])
    p.add_argument("--sweep-y", type=str, default=CONFIG["sweep_y"])
    p.add_argument("--sweep-x-grid", type=str, default=CONFIG["sweep_x_grid"])
    p.add_argument("--sweep-y-grid", type=str, default=CONFIG["sweep_y_grid"])
    p.add_argument("--sweep-repeats", type=int, default=CONFIG["sweep_repeats"])
    return p


# Print a concise run header showing resolved high-level parameters.
def _print_startup_summary(args: argparse.Namespace, rmse_mid: float, tmax: float, run_prefix: str) -> None:
    lines: List[str] = []
    lines.append("\n==================== Effective run parameters ====================")
    lines.append(f"mode               : {'Gillespie SSA' if args.gillespie else 'Legacy discrete-time'}")
    lines.append(f"output_prefix      : {run_prefix}")
    lines.append("-- Ecology/selection --")
    lines.append(f"alpha              : {args.alpha}")
    lines.append(f"mutation_rate      : {args.mutation_rate}")
    lines.append(f"migration_rate     : {args.migration_rate}")
    lines.append(f"recruit_prob       : {args.recruit_prob}")
    lines.append(f"r0                 : {args.r0}")
    lines.append(f"K0 / Kistart       : {args.K0} / {args.Kistart}")
    lines.append(f"initial reserve K  : {float(args.K0) - float(args.nenv) * float(args.Kistart)}")
    lines.append(f"fitcost0           : {args.fitcost0}")
    lines.append(f"imm_effort0        : {args.imm_effort0}")
    lines.append("-- Selection --")
    lines.append(f"rmse_mid           : {rmse_mid}")
    lines.append("-- Learning --")
    lines.append(f"epochs_per_K       : {args.epochs_per_K}")
    lines.append(f"init epochs/env    : {int(round(float(args.epochs_per_K) * float(args.Kistart)))} at K=Kistart")
    if args.gillespie:
        lines.append(f"tmax               : {tmax}")
        lines.append(f"sample_dt          : {args.sample_dt}")
    else:
        lines.append(f"iterations         : {args.iterations}")
    lines.append("-- Problem size --")
    lines.append(f"n_agents           : {args.n_agents}")
    lines.append(f"nenv               : {args.nenv}")
    lines.append(f"env_type / env_scheme : {getattr(args, 'env_type', None)} / {getattr(args, 'env_scheme', None)}")
    lines.append(f"x_size / y_size    : {args.x_size} / {args.y_size}")
    lines.append(f"ndata / nterms     : {args.ndata} / {args.nterms}")
    lines.append(f"output_noise       : {args.output_noise}")
    lines.append("-- Outputs --")
    lines.append(f"inherit_weights    : {args.inherit_weights}")
    lines.append(f"no_plots           : {args.no_plots}")
    lines.append(f"seed               : {args.seed}")
    lines.append(f"run_repeats        : {getattr(args, 'run_repeats', 1)}")
    lines.append(f"sweep              : {args.sweep}")
    if args.sweep:
        lines.append(f"sweep_x / sweep_y  : {args.sweep_x} / {args.sweep_y}")
    lines.append("===============================================================\n")
    print("\n".join(lines))


# Format values for readable final configuration reporting.
def _format_config_value(value: object) -> str:
    """Return a compact, readable representation for final parameter printing."""
    if value is None:
        return "None"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


# Enumerate effective configuration values after CLI parsing and derived defaults.
def _effective_config_items(args: argparse.Namespace) -> List[Tuple[str, object]]:
    """Return CONFIG keys with the values actually used after CLI overrides.

    CONFIG is the hand-editable source of defaults. At runtime, command-line
    arguments may override those defaults, so this reports each CONFIG key using
    the corresponding value on ``args`` whenever it exists.
    """
    items: List[Tuple[str, object]] = []
    for key, default_value in CONFIG.items():
        items.append((key, getattr(args, key, default_value)))
    return items


# Print a complete configuration report suitable for logging/reproducibility.
def _print_final_configuration_report(args: argparse.Namespace, rmse_mid: float, tmax: float, run_prefix: str) -> None:
    """Print all CONFIG parameters and resolved architecture-limit details.

    This is intentionally printed at the end of the program so that the complete
    run output contains a reproducibility footer. Values shown for CONFIG keys
    are the effective values used in the run after command-line overrides.
    """
    print("\n==================== Final run configuration ====================")
    print("CONFIG parameters (effective values after command-line overrides):")
    for key, value in _effective_config_items(args):
        print(f"  {key}: {_format_config_value(value)}")

    print("\nResolved parameters:")
    print(f"  env_scheme: {args.env_scheme}")
    print(f"  rmse_mid_used: {_format_config_value(rmse_mid)}")
    print(f"  tmax_used: {_format_config_value(tmax)}")
    print(f"  output_prefix_used: {run_prefix}")

    print("\nArchitecture mutation limits actually used:")
    print(f"  layer_mutation_deltas: {MUTATION_LAYER_DELTA_CHOICES}")
    print("  max_layers_reachable_by_mutation: unbounded (no upper cap in mutate_event; layers can increase by +1 per mutation event)")
    print(f"  node_mutation_deltas: {MUTATION_NODE_DELTA_CHOICES}")
    print(f"  min_nodes_reachable_by_mutation: {NODE_MIN}")
    print(f"  max_nodes_reachable_by_mutation: {NODE_MAX}")

    if bool(getattr(args, "random_initial_architecture", False)):
        print("\nInitial architecture mode:")
        print("  random_initial_architecture: True")
        print(f"  initial_layers_range: {INIT_LAYER_MIN}..{int(getattr(args, 'init_layer_max', INIT_LAYER_MAX_DEFAULT))}")
        print(f"  initial_nodes_range: {NODE_MIN}..{NODE_MAX} in steps of {NODE_STEP}")
        print(f"  initial_activation_choices: {ACTIVATION_CHOICES}")
        print(f"  initial_optimizer_choices: {OPTIMIZER_CHOICES}")
    else:
        fixed_arch = sample_initial_architecture(False)
        print("\nInitial architecture features for non-random initial architectures:")
        print("  random_initial_architecture: False")
        print(f"  layers: {fixed_arch['m']}")
        print(f"  nodes: {fixed_arch['nodes']}")
        print(f"  activation: {fixed_arch['activation']}")
        print(f"  optimizer: {fixed_arch['optimizer']}")
    print("===============================================================\n")

# Combine terminal population summaries with architecture-level multitask metrics.
def _summarise_agents_for_output(agents: List[AI_Agent], envs: List[Environment], final_df: pd.DataFrame) -> Dict[str, object]:
    """Final run summary, including the multi-task architecture metrics."""
    summ = summarize_run(final_df)
    mt = compute_architecture_metrics_from_agents(agents, envs, compute_multitask=True)
    summ.update({
        "BestVsSecondMultiTaskAccRatio": mt.get("BestVsSecondMultiTaskAccRatio", np.nan),
        "ArchMultiTaskAccEntropy": mt.get("ArchMultiTaskAccEntropy", np.nan),
    })
    return summ


# Average numeric output columns, either globally or within supplied groups.
def _average_numeric_columns(df: pd.DataFrame, group_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """Return mean/std/count for all numeric columns, optionally by grouping columns."""
    if df is None or df.empty:
        return pd.DataFrame()
    group_cols = group_cols or []
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in group_cols]
    if not numeric_cols:
        return pd.DataFrame()
    if group_cols:
        out = df.groupby(group_cols, dropna=False)[numeric_cols].agg(["mean", "std", "count"]).reset_index()
    else:
        out = df[numeric_cols].agg(["mean", "std", "count"]).T.reset_index().rename(columns={"index": "Metric"})
    # Flatten possible MultiIndex columns from groupby aggregation.
    out.columns = ["_".join([str(x) for x in col if str(x)]) if isinstance(col, tuple) else str(col) for col in out.columns]
    return out


# Average time-course CSV files from repeated runs on their shared time index.
def _average_timecourse_csvs(paths: List[str], output_path: str, index_col: str = "Time") -> Optional[pd.DataFrame]:
    """Average aligned time-course CSV files over repeats and write the result."""
    frames: List[pd.DataFrame] = []
    for path in paths:
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        if df.empty or index_col not in df.columns:
            continue
        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != index_col]
        if not numeric_cols:
            continue
        frames.append(df[[index_col] + numeric_cols])
    if not frames:
        return None
    all_df = pd.concat(frames, ignore_index=True)
    avg = all_df.groupby(index_col, as_index=False).mean(numeric_only=True)
    avg.to_csv(output_path, index=False)
    return avg


# Average architecture-distribution outputs over independent repeats.
def _average_architecture_distribution_frames(
    frames: List[pd.DataFrame],
    output_path: str,
    top_n: int = ARCHITECTURE_DISTRIBUTION_TOP_N,
    repeats: Optional[int] = None,
) -> Optional[pd.DataFrame]:
    """Average final architecture proportions over independent repeats.

    Each input frame should contain one repeat's architecture distribution with
    columns ``Architecture``, ``Count``, ``Proportion`` and ``Repeat``. Missing
    architectures in a repeat are treated as having proportion zero, so the
    returned top architectures are ranked by mean proportion over repeats, not
    by their rank in any single repeat.
    """
    clean_frames: List[pd.DataFrame] = []
    for df in frames:
        if df is None or df.empty:
            continue
        required = {"Architecture", "Proportion", "Repeat"}
        if not required.issubset(df.columns):
            continue
        tmp = df.copy()
        tmp["Architecture"] = tmp["Architecture"].astype(str)
        tmp["Proportion"] = pd.to_numeric(tmp["Proportion"], errors="coerce").fillna(0.0)
        tmp["Repeat"] = pd.to_numeric(tmp["Repeat"], errors="coerce").astype("Int64")
        if "Count" in tmp.columns:
            tmp["Count"] = pd.to_numeric(tmp["Count"], errors="coerce").fillna(0.0)
        else:
            tmp["Count"] = np.nan
        tmp = tmp.dropna(subset=["Repeat"])
        clean_frames.append(tmp[["Architecture", "Count", "Proportion", "Repeat"]])

    if not clean_frames:
        return None

    all_df = pd.concat(clean_frames, ignore_index=True)
    if all_df.empty:
        return None

    if repeats is None:
        repeat_values = sorted(int(r) for r in all_df["Repeat"].dropna().unique())
    else:
        repeat_values = list(range(int(repeats)))
    if not repeat_values:
        return None

    prop_wide = (
        all_df.pivot_table(
            index="Architecture",
            columns="Repeat",
            values="Proportion",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reindex(columns=repeat_values, fill_value=0.0)
    )
    count_wide = (
        all_df.pivot_table(
            index="Architecture",
            columns="Repeat",
            values="Count",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reindex(columns=repeat_values, fill_value=0.0)
    )

    out = pd.DataFrame({
        "Architecture": prop_wide.index,
        "Count": count_wide.mean(axis=1).values,
        "Proportion": prop_wide.mean(axis=1).values,
        "StdProportion": prop_wide.std(axis=1, ddof=1).fillna(0.0).values,
        "Repeats": len(repeat_values),
    })
    out = out.sort_values(
        ["Proportion", "Architecture"],
        ascending=[False, True],
        kind="mergesort",
    ).head(int(top_n)).reset_index(drop=True)
    out.to_csv(output_path, index=False)
    return out

# Average per-epoch final-minus-accuracy logs over repeats.
def _average_epoch_accuracy_gap_csvs(paths: List[str], output_path: str) -> Optional[pd.DataFrame]:
    """Average final-minus-accuracy rows over repeats/cycles/agents by epoch."""
    frames: List[pd.DataFrame] = []
    for path in paths:
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        if df.empty or "Epoch" not in df.columns or "FinalMinusAccuracy" not in df.columns:
            continue
        frames.append(df[["Epoch", "FinalMinusAccuracy"]])
    if not frames:
        return None
    all_df = pd.concat(frames, ignore_index=True)
    all_df["Epoch"] = pd.to_numeric(all_df["Epoch"], errors="coerce")
    all_df["FinalMinusAccuracy"] = pd.to_numeric(all_df["FinalMinusAccuracy"], errors="coerce")
    all_df = all_df.dropna(subset=["Epoch", "FinalMinusAccuracy"])
    if all_df.empty:
        return None
    avg = (all_df.groupby("Epoch", as_index=False)
                 .agg(AvgFinalMinusAccuracy=("FinalMinusAccuracy", "mean"),
                      N=("FinalMinusAccuracy", "count"))
                 .sort_values("Epoch"))
    avg["Epoch"] = avg["Epoch"].astype(int)
    avg.to_csv(output_path, index=False)
    return avg


# Run independent non-sweep repeats and write per-repeat plus averaged outputs.
def run_repeated_non_sweep(args: argparse.Namespace, rmse_mid: float, tmax: float, run_prefix: str) -> pd.DataFrame:
    """Run independent non-sweep repeats and write averaged final/time-course outputs."""
    repeats = max(1, int(getattr(args, "run_repeats", 1)))
    run_rows: List[Dict[str, object]] = []
    task_rows: List[pd.DataFrame] = []

    pop_files: List[str] = []
    k_files: List[str] = []
    arch_files: List[str] = []
    arch_distribution_frames: List[pd.DataFrame] = []
    learn_curve_files: List[str] = []
    epoch_accuracy_files: List[str] = []

    last_envs: List[Environment] = []
    last_agents: List[AI_Agent] = []
    last_final_df = pd.DataFrame()

    for rep in range(repeats):
        if args.seed is not None:
            rep_seed = int(args.seed) + rep
            random.seed(rep_seed)
            np.random.seed(rep_seed)
            try:
                tf.random.set_seed(rep_seed)
            except Exception:
                pass
        rep_prefix = f"{run_prefix}_rep{rep}" if repeats > 1 else run_prefix
        kwargs = dict(
            output_noise=float(args.output_noise),
            nterms=int(args.nterms),
            n=int(args.n_agents),
            x_size=int(args.x_size),
            y_size=int(args.y_size),
            r0=float(args.r0),
            dK=int(args.dK),
            mutation_rate=float(args.mutation_rate),
            migration_rate=float(args.migration_rate),
            recruit_prob=float(args.recruit_prob),
            K0=float(args.K0),
            Kistart=float(args.Kistart),
            alpha=float(args.alpha),
            ndata=int(args.ndata),
            epochs_per_K=float(args.epochs_per_K),
            nenv=int(args.nenv),
            fitcost0=float(args.fitcost0),
            imm_effort0=float(args.imm_effort0),
            rmse_mid=float(rmse_mid),
            make_plots=(not bool(args.no_plots)) and repeats == 1,
            output_prefix=rep_prefix,
            inherit_weights=bool(args.inherit_weights),
            random_initial_architecture=bool(args.random_initial_architecture),
            init_layer_max=int(args.init_layer_max),
            env_scheme=args.env_scheme,
            write_outputs=True,
        )
        if args.gillespie:
            envs, agents, final_df = simulate_agents_gillespie(tmax=float(tmax), sample_dt=float(args.sample_dt), **kwargs)
        else:
            envs, agents, final_df = simulate_agents(iterations=int(args.iterations), **kwargs)

        last_envs, last_agents, last_final_df = envs, agents, final_df

        # For repeated runs, average architecture proportions over repeats.
        # Use the *full* final distribution for each repeat here; the per-repeat
        # CSVs written by simulate_agents(_gillespie) are intentionally top-8
        # only, which is not enough to identify the top 8 by mean proportion.
        full_arch_dist = compute_architecture_distribution_from_agents(
            agents,
            top_n=max(ARCHITECTURE_DISTRIBUTION_TOP_N, len(agents)),
        )
        if not full_arch_dist.empty:
            full_arch_dist["Repeat"] = rep
            arch_distribution_frames.append(full_arch_dist)

        summ = _summarise_agents_for_output(agents, envs, final_df)
        summ.update({"Repeat": rep, "Seed": (None if args.seed is None else int(args.seed) + rep), "Survived": int(sweep_survival_check(final_df))})
        run_rows.append(summ)

        by_task = summarize_by_task(final_df)
        by_task["Repeat"] = rep
        task_rows.append(by_task)

        file_prefix = (rep_prefix + "__") if rep_prefix else ""

        # Always make the per-repeat final architecture-distribution plot when
        # plots are enabled.  In repeated runs the simulation itself is called
        # with make_plots=False to avoid writing every diagnostic PDF for every
        # repeat, but the averaged architecture-distribution PDF is still
        # produced below.  This explicit call adds the matching single-repeat
        # architecture-distribution PDFs, e.g.
        #   <run_prefix>_rep0__architecture_distribution_top8.pdf
        #   <run_prefix>_rep1__architecture_distribution_top8.pdf
        # while preserving the existing averaged file
        #   <run_prefix>__avg_architecture_distribution_top8.pdf
        if (not bool(args.no_plots)) and (full_arch_dist is not None) and (not full_arch_dist.empty):
            _plot_architecture_distribution(
                full_arch_dist,
                file_prefix,
                top_n=ARCHITECTURE_DISTRIBUTION_TOP_N,
            )

        pop_files.append(f"{file_prefix}population_trend_per_environment.csv")
        k_files.append(f"{file_prefix}carrying_capacity_per_environment.csv")
        arch_files.append(f"{file_prefix}architecture_metrics_over_time.csv")
        learn_curve_files.append(f"{file_prefix}learn_events_vs_avg_rmse.csv")
        epoch_accuracy_files.append(f"{file_prefix}learn_epoch_accuracy_history.csv")

    repeat_summary = pd.DataFrame(run_rows)
    repeat_summary.to_csv(f"{run_prefix}__repeat_summary.csv", index=False)
    avg_summary = _average_numeric_columns(repeat_summary)
    avg_summary.to_csv(f"{run_prefix}__summary_over_repeats.csv", index=False)

    if task_rows:
        task_repeat_summary = pd.concat(task_rows, ignore_index=True)
        task_repeat_summary.to_csv(f"{run_prefix}__task_repeat_summary.csv", index=False)
        task_avg = _average_numeric_columns(task_repeat_summary, group_cols=["Task", "TaskGroup"])
        task_avg.to_csv(f"{run_prefix}__task_summary_over_repeats.csv", index=False)

    if repeats > 1:
        avg_pop = _average_timecourse_csvs(pop_files, f"{run_prefix}__avg_population_trend_per_environment.csv")
        avg_k = _average_timecourse_csvs(k_files, f"{run_prefix}__avg_carrying_capacity_per_environment.csv")
        avg_arch = _average_timecourse_csvs(arch_files, f"{run_prefix}__avg_architecture_metrics_over_time.csv")
        _average_timecourse_csvs(learn_curve_files, f"{run_prefix}__avg_learn_events_vs_avg_rmse.csv", index_col="LearnEvents")
        avg_epoch_gap = _average_epoch_accuracy_gap_csvs(epoch_accuracy_files, f"{run_prefix}__avg_epoch_vs_avg_final_minus_accuracy.csv")
        avg_arch_dist = _average_architecture_distribution_frames(
            arch_distribution_frames,
            f"{run_prefix}__avg_architecture_distribution_top{ARCHITECTURE_DISTRIBUTION_TOP_N}.csv",
            top_n=ARCHITECTURE_DISTRIBUTION_TOP_N,
            repeats=repeats,
        )

        if not bool(args.no_plots):
            if avg_pop is not None:
                pop = avg_pop.set_index("Time")
                _plot_population_time(list(pop.index.astype(float)), {c: list(pop[c]) for c in pop.columns}, f"{run_prefix}__avg_")
            if avg_k is not None:
                kk = avg_k.set_index("Time")
                _plot_capacity_time(list(kk.index.astype(float)), {c: list(kk[c]) for c in kk.columns}, f"{run_prefix}__avg_")
            if avg_epoch_gap is not None:
                _plot_final_minus_accuracy_by_epoch(avg_epoch_gap, f"{run_prefix}__avg_final_minus_accuracy_by_epoch.pdf", title_prefix="Average ")
            if avg_arch_dist is not None:
                _plot_architecture_distribution(avg_arch_dist, f"{run_prefix}__avg_", top_n=ARCHITECTURE_DISTRIBUTION_TOP_N)
            if avg_arch is not None:
                avg_time_metric_labels = {
                    "ArchFreqEntropy": (
                        "Entropy of architecture distributions over time",
                        r"Shannon entropy $H$",
                    ),
                    "PropMostFreqArch": (
                        "Proportion of agents with dominant architecture over time",
                        "Proportion[dominant architecture]",
                    ),
                }
                for col in [c for c in avg_arch.columns if c != "Time"]:
                    title, ylabel = avg_time_metric_labels.get(col, (f"Average {col} over repeats", col))
                    _plot_time_metric(
                        list(avg_arch["Time"].astype(float)),
                        list(avg_arch[col].astype(float)),
                        title,
                        ylabel,
                        f"{run_prefix}__avg_{col}_t.pdf",
                    )

    print("Final summary over repeats:")
    print(avg_summary)
    print(f"Repeats: {repeats}")
    print(f"Survivors in final repeat: {len(last_agents)}")
    return repeat_summary

# Main CLI entry point: parse arguments, seed RNGs, dispatch sweep or run mode.
def main() -> None:
    args = build_arg_parser().parse_args()
    args.env_scheme = resolve_env_scheme(args.env_scheme or args.env_type)

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        try:
            tf.random.set_seed(args.seed)
        except Exception:
            pass

    rm = _resolve_rmse_mid(float(args.alpha), args.rmse_mid)
    tmax = _resolve_tmax(args.tmax, int(args.iterations))
    run_prefix = args.output_prefix or f"alpha{args.alpha}_mu{args.mutation_rate}"

    _print_startup_summary(args, rm, tmax, run_prefix)

    if args.sweep:
        sweep_x = str(args.sweep_x)
        sweep_y = str(args.sweep_y)
        x_list = _parse_csv_floats(args.sweep_x_grid)
        y_list = _parse_csv_floats(args.sweep_y_grid)
        if x_list is None:
            x_list = [float(getattr(args, sweep_x))]
        if y_list is None:
            y_list = [float(getattr(args, sweep_y))]
        out = run_parameter_sweep(sweep_x, sweep_y, x_list, y_list, args, repeats=int(args.sweep_repeats))
        print(out)
        _print_final_configuration_report(args, rm, tmax, run_prefix)
        return

    repeat_summary = run_repeated_non_sweep(args, rm, tmax, run_prefix)
    if int(getattr(args, "run_repeats", 1)) == 1 and not repeat_summary.empty:
        print("Final summary:")
        print(pd.Series(repeat_summary.iloc[0].to_dict()))
    _print_final_configuration_report(args, rm, tmax, run_prefix)



if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise SystemExit(1)

