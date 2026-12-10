static void make_weight_block_quantize_param(const char* param_data, int quantize_term, std::vector<char>& param_data_wq)
{
    const int weight_bits = quantize_term / 100;
    const int format_code = quantize_term % 100 / 10;
    const int block_size_code = quantize_term % 10;
    const bool valid_weight_block_quantize = (weight_bits == 4 || weight_bits == 6 || weight_bits == 8) && (format_code == 0 || format_code == 1) && block_size_code >= 0 && block_size_code <= 2;
    char quantize_term_param[16];
    const int quantize_term_param_length = sprintf(quantize_term_param, "18=%d", quantize_term);

    const char* line = param_data;

    while (*line)
    {
        const char* line_end = strchr(line, '\n');
        if (!line_end)
            line_end = line + strlen(line);

        bool use_weight_block_quantize = false;
        const char* quantize_term_ptr = 0;
        const char* quantize_term_end = 0;

        if (line_end - line > 5 && memcmp(line, "Gemm ", 5) == 0)
        {
            int transA = 0;
            int transB = 0;
            int constantA = 0;
            int constantB = 0;
            int constantN = 0;
            int constantK = 0;
            int output_N1M = 0;
            int output_elempack = 0;
            int output_elemtype = 0;
            int output_transpose = 0;
            int gemm_quantize_term = 0;
            int bottom_count = 0;
            int top_count = 0;
            int param_index = -1;
            int token_index = 0;
            const char* ptr = line;

            while (ptr < line_end)
            {
                const char* token = ptr;
                while (ptr < line_end && *ptr != ' ')
                    ptr++;

                if (token_index == 2)
                    sscanf(token, "%d", &bottom_count);
                if (token_index == 3)
                {
                    sscanf(token, "%d", &top_count);
                    param_index = 4 + bottom_count + top_count;
                }

                if (param_index != -1 && token_index >= param_index)
                {
                    int id;
                    int value;
                    if (sscanf(token, "%d=%d", &id, &value) == 2)
                    {
                        if (id == 2) transA = value;
                        if (id == 3) transB = value;
                        if (id == 4) constantA = value;
                        if (id == 5) constantB = value;
                        if (id == 8) constantN = value;
                        if (id == 9) constantK = value;
                        if (id == 11) output_N1M = value;
                        if (id == 12) output_elempack = value;
                        if (id == 13) output_elemtype = value;
                        if (id == 14) output_transpose = value;
                        if (id == 18)
                        {
                            gemm_quantize_term = value;
                            quantize_term_ptr = token;
                            quantize_term_end = ptr;
                        }
                    }
                }

                while (ptr < line_end && *ptr == ' ')
                    ptr++;
                token_index++;
            }

            use_weight_block_quantize = valid_weight_block_quantize && constantA == 0 && constantB == 1 && transB == 1 && (transA == 0 || (weight_bits == 8 && transA == 1)) && constantN > 0 && constantK > 0 && (weight_bits == 8 || output_N1M == 0) && output_elempack >= 0 && (weight_bits == 8 || output_elempack == 0) && (output_elemtype == 0 || output_elemtype == 1) && (output_transpose == 0 || (weight_bits == 8 && output_transpose == 1)) && gemm_quantize_term == 0;
        }

        if (use_weight_block_quantize && quantize_term_ptr)
        {
            size_t old_size = param_data_wq.size();
            param_data_wq.resize(old_size + quantize_term_ptr - line + quantize_term_param_length + line_end - quantize_term_end);
            char* outptr = param_data_wq.data() + old_size;
            memcpy(outptr, line, quantize_term_ptr - line);
            outptr += quantize_term_ptr - line;
            memcpy(outptr, quantize_term_param, quantize_term_param_length);
            outptr += quantize_term_param_length;
            memcpy(outptr, quantize_term_end, line_end - quantize_term_end);
        }
        else
        {
            size_t old_size = param_data_wq.size();
            param_data_wq.resize(old_size + line_end - line + (use_weight_block_quantize ? quantize_term_param_length + 1 : 0));
            char* outptr = param_data_wq.data() + old_size;
            memcpy(outptr, line, line_end - line);
            if (use_weight_block_quantize)
            {
                outptr[line_end - line] = ' ';
                memcpy(outptr + (line_end - line) + 1, quantize_term_param, quantize_term_param_length);
            }
        }

        if (*line_end == '\n')
        {
            param_data_wq.push_back('\n');
            line = line_end + 1;
        }
        else
        {
            line = line_end;
        }
    }

    param_data_wq.push_back('\0');
}
