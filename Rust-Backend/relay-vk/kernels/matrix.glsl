#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#define MA coopmat<float16_t,gl_ScopeSubgroup,16,16,gl_MatrixUseA>
#define MB coopmat<float16_t,gl_ScopeSubgroup,16,16,gl_MatrixUseB>
#define MD coopmat<float,gl_ScopeSubgroup,16,16,gl_MatrixUseAccumulator>
