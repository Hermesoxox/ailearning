# 主机端验证用 Makefile（用 gcc 跑逐位/整链路测试，不是给 F28P55 烧录用的）。
# F28P55 部署请用 CCS + C2000Ware，见 README。
CC ?= gcc
CFLAGS ?= -O2 -Wall

.PHONY: test clean
test: pc_test pc_pipeline_test
	./pc_test
	./pc_pipeline_test

pc_test: pc_test.c afci_cnn.c
	$(CC) $(CFLAGS) -o $@ $^

pc_pipeline_test: pc_pipeline_test.c afci_cnn.c afci_preproc.c
	$(CC) $(CFLAGS) -o $@ $^ -lm

clean:
	rm -f pc_test pc_pipeline_test
