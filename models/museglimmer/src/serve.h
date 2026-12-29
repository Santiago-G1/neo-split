// Persistent greedy speculative-decode server for the Project-Muse HTTP front-end.
#pragma once

#include <string>

// Protocol: whitespace-separated commands on stdin, line records on stdout.
//   GEN <n_prompt> <max_new> <n_stops> <stop_id>... <prompt_id>...   -> BEGIN/TOK/END
//   PING -> PONG
//   QUIT
int serve_loop(const std::string & model, const std::string & draft_path,
               int max_ctx, int max_chunk, int n_draft);
