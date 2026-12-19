LIB = vendor/ft8_lib
FT8_REV := 9fec6ca39886edbf96f4f5e71edc76da5074e871
PYTHON ?= python3
export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 1

.PHONY: all deps test demo check-lib
all: vendor/codec.so

# Explicit network step. Never reset an existing checkout.
deps:
	@if [ ! -e $(LIB) ]; then \
		git clone https://github.com/kgoba/ft8_lib.git $(LIB) && \
		git -C $(LIB) checkout --detach $(FT8_REV); \
	fi
	@$(MAKE) check-lib

check-lib:
	@test -f $(LIB)/ft8/decode.c && test "$$(git -C $(LIB) rev-parse HEAD)" = $(FT8_REV) || \
		{ echo 'Expected ft8_lib $(FT8_REV). Run make deps or inspect your existing checkout.' >&2; exit 1; }

vendor/codec.so: native/codec.c native/ordered.c $(wildcard $(LIB)/ft8/*.[ch]) Makefile | check-lib
	$(CC) $(CPPFLAGS) -O3 -Wall -fPIC $(CFLAGS) -shared -I$(LIB) $(filter %.c,$^) $(LDFLAGS) -o $@.new -lm
	mv $@.new $@

test: all
	$(PYTHON) -m pytest -q

demo: all
	$(PYTHON) -m deepft8 decode $(LIB)/test/wav/20m_busy/test_07.wav
