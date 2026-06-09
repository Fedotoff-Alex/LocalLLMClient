#if BUILD_DOCC
@preconcurrency @_implementationOnly import llama
#elseif canImport(llama)
@preconcurrency private import llama
#else
@preconcurrency import LocalLLMClientLlamaC
#endif
import LocalLLMClientCore

public extension Context {
    @discardableResult
    func decode() throws(LLMError) -> Int32 {
        let numberOfTokens = batch.n_tokens
        guard batch.n_tokens > 0 else {
            return 0 // no data to decode
        }

        if parameter.context < position + batch.n_tokens {
            throw LLMError.failedToDecode(reason: "context size exceeded[\(parameter.context) < \(position + batch.n_tokens)]")
        }

        batch.logits[Int(batch.n_tokens) - 1] = 1

        guard llama_decode(context, batch) == 0 else {
            throw .failedToDecode(reason: "batch decode failed")
        }

        batch.clear()

        return numberOfTokens
    }

    func decode(text: String, addBos: Bool = false) throws(LLMError) {
        let startPosition = position
        let tokens = [llama_token](text, addBos: addBos, special: true, vocab: vocab)

        // Split tokens into chunks based on parameter.batch to avoid buffer overflow
        let chunkSize = parameter.batch
        for chunkStart in stride(from: 0, to: tokens.count, by: chunkSize) {
            let chunk = tokens[chunkStart..<min(chunkStart + chunkSize, tokens.count)]

            let chunkOffset = startPosition + llama_pos(chunkStart)
            for (index, token) in chunk.enumerated() {
                batch.add(id: token, pos: chunkOffset + llama_pos(index), seq_ids: [0], logits: false)
            }
            try decode()
        }
    }

    /// decode с переиспользованием KV общего префикса (dopishi, для автокомплита).
    /// Сравнивает токены нового промпта с прошлым (cachedTokens), удаляет KV только после
    /// точки расхождения (llama_memory_seq_rm) и декодирует ЛИШЬ новый хвост. При наборе
    /// меняется конец строки -> считаем 1-2 токена вместо всего промпта.
    func decodeReusingPrefix(text: String, addBos: Bool = false) throws(LLMError) {
        let newTokens = [llama_token](text, addBos: addBos, special: true, vocab: vocab)
        guard !newTokens.isEmpty else { clear(); return }

        // длина общего префикса с прошлым промптом
        var common = 0
        let maxCommon = min(cachedTokens.count, newTokens.count)
        while common < maxCommon, cachedTokens[common] == newTokens[common] { common += 1 }
        // нужен минимум один НОВЫЙ токен - на нём берутся logits для генерации
        if common == newTokens.count { common = newTokens.count - 1 }

        // удаляем KV после общего префикса (старый хвост промпта + прошлая генерация)
        if let kv = llama_get_memory(context) {
            llama_memory_seq_rm(kv, 0, llama_pos(common), -1)
        }
        batch.clear()
        logprobSum = 0
        logprobCount = 0

        // декодируем только суффикс начиная с позиции common
        let suffix = Array(newTokens[common...])
        let chunkSize = parameter.batch
        for chunkStart in stride(from: 0, to: suffix.count, by: chunkSize) {
            let chunk = suffix[chunkStart..<min(chunkStart + chunkSize, suffix.count)]
            let chunkOffset = llama_pos(common) + llama_pos(chunkStart)
            for (index, token) in chunk.enumerated() {
                batch.add(id: token, pos: chunkOffset + llama_pos(index), seq_ids: [0], logits: false)
            }
            try decode()
        }
        cachedTokens = newTokens
    }
}
