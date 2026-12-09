

PYTHON          ?= python
SKMTEA_ROOT     ?=
KIRNO_DATA_ROOT ?=
CKPT            ?=
WANDB_PROJECT   ?= kirno
WANDB_MODE      ?= offline
ARGS            ?=

NEURALOP := neuraloperator @ git+https://github.com/ramdaftari/neuraloperator@90ef5877f69405d94a5dbe3df22f86f2836f9ef3

export PYTHONPATH := $(CURDIR)
export SKMTEA_ROOT KIRNO_DATA_ROOT WANDB_MODE
export KIRNO_RAW_ROOT := $(SKMTEA_ROOT)/files_recon_calib-24

TRAIN_ENV := OMPI_COMM_WORLD_RANK=0 OMPI_COMM_WORLD_SIZE=1 OMPI_COMM_WORLD_LOCAL_RANK=0 \
             SEED=42 DETERMINISTIC=0 SAVE_TOP_K=3
MODEL     := --cas 1 --ks 5 5 5 --chans 18 --pools 4

need = $(if $($(1)),,$(error set $(1)=... on the command line))

.PHONY: help install data-skmtea train-skmtea-qr train-skmtea-hr test-skmtea-qr test-skmtea-hr

help:
	@echo "make install                                   install the pinned environment"
	@echo "make data-skmtea   SKMTEA_ROOT=.. KIRNO_DATA_ROOT=..   write the SKM-TEA splits and build the QR and HR LMDBs"
	@echo "make train-skmtea-qr KIRNO_DATA_ROOT=..        train at quarter resolution (128x128x80)"
	@echo "make train-skmtea-hr KIRNO_DATA_ROOT=..        train at half resolution (256x256x160)"
	@echo "make test-skmtea-qr  CKPT=.. KIRNO_DATA_ROOT=.. SKMTEA_ROOT=..   test a QR-trained model on QR/HR/full res"
	@echo "make test-skmtea-hr  CKPT=.. KIRNO_DATA_ROOT=.. SKMTEA_ROOT=..   test an HR-trained model on QR/HR/full res"
	@echo "Extra flags for the underlying script go in ARGS=\"...\"."

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install --no-deps "$(NEURALOP)"

data-skmtea:
	$(call need,SKMTEA_ROOT)$(call need,KIRNO_DATA_ROOT)
	$(PYTHON) data/gen_split_csv.py
	$(PYTHON) data/preprocess_skmtea.py

train-skmtea-qr:
	$(call need,KIRNO_DATA_ROOT)
	$(TRAIN_ENV) RUN_NAME=skmtea_qr $(PYTHON) scripts/train.py --config-dir configs -cn skmtea_qr \
	  dataset.root_dir=$(KIRNO_DATA_ROOT)/skmtea_train_128x128x80_4x_lmdb \
	  val_dataset.root_dir=$(KIRNO_DATA_ROOT)/skmtea_val_128x128x80_4x_lmdb \
	  logging.project=$(WANDB_PROJECT) logging.name=skmtea_qr $(ARGS)

train-skmtea-hr:
	$(call need,KIRNO_DATA_ROOT)
	$(TRAIN_ENV) RUN_NAME=skmtea_hr $(PYTHON) scripts/train.py --config-dir configs -cn skmtea_hr \
	  dataset.root_dir=$(KIRNO_DATA_ROOT)/skmtea_train_256x256x160_4x_lmdb \
	  val_dataset.root_dir=$(KIRNO_DATA_ROOT)/skmtea_val_256x256x160_4x_lmdb \
	  logging.project=$(WANDB_PROJECT) logging.name=skmtea_hr $(ARGS)

test-skmtea-qr:
	$(call need,CKPT)$(call need,KIRNO_DATA_ROOT)$(call need,SKMTEA_ROOT)
	$(PYTHON) scripts/test.py --ckpt $(CKPT) --label skmtea_qr --grids qr,hr,fr $(MODEL) \
	  --train-shape 128 128 80 --train-cutoff 0.08 --hr-cas-cutoff 0.08 --fr-cas-cutoff 0.0761 \
	  --out-dir results/skmtea_qr $(ARGS)
	$(PYTHON) utils/eval.py --aggregate results/skmtea_qr --label skmtea_qr

test-skmtea-hr:
	$(call need,CKPT)$(call need,KIRNO_DATA_ROOT)$(call need,SKMTEA_ROOT)
	$(PYTHON) scripts/test.py --ckpt $(CKPT) --label skmtea_hr --grids qr,hr,fr $(MODEL) \
	  --train-shape 256 256 160 --train-cutoff 0.04 --qr-cas-cutoff 0.0374 --fr-cas-cutoff 0.04 \
	  --out-dir results/skmtea_hr $(ARGS)
	$(PYTHON) utils/eval.py --aggregate results/skmtea_hr --label skmtea_hr
