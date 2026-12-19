LIB = vendor/ft8_lib
vendor/codec.so: codec.c ordered.c $(wildcard $(LIB)/ft8/*.c)
	$(CC) -O3 -Wall -fPIC -shared -I$(LIB) $^ -o $@.new -lm
	mv $@.new $@
