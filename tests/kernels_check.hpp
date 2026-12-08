#pragma once

/// The largest difference between HeadAttention and a plain loop, over row
/// counts around its block sizes. Compiled with AVX-512.
double AttentionError();
