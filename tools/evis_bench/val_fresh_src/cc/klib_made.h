/* What klib's macros make for the types of klib_btree.c. Nothing else is in this file, so all code with a line in it is klib's. */
#define row_order(a, b) (((a).key > (b).key) - ((a).key < (b).key))
#define row_before(a, b) ((a).value < (b).value || ((a).value == (b).value && (a).key < (b).key))
KBTREE_INIT(rows, row_t, row_order)
KSORT_INIT(rows, row_t, row_before)
