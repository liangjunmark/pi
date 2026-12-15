import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { type AssistantMessage, type Model, normalizeContext, type TranscriptContext } from "@earendil-works/pi-ai";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
	type CompactionPreparation,
	compact,
	completeSummarization,
	generateSummary,
	generateSummaryWithUsage,
	prepareCompaction,
} from "../src/core/compaction/index.ts";

const { completeSimpleMock } = vi.hoisted(() => ({
	completeSimpleMock: vi.fn(),
}));

vi.mock("@earendil-works/pi-ai/compat", async (importOriginal) => {
	const actual = await importOriginal<typeof import("@earendil-works/pi-ai/compat")>();
	return {
		...actual,
		completeSimple: completeSimpleMock,
	};
});

function createModel(
	reasoning: boolean,
	maxTokens = 8192,
	compat?: Model<"anthropic-messages">["compat"],
): Model<"anthropic-messages"> {
	return {
		id: reasoning ? "reasoning-model" : "non-reasoning-model",
		name: reasoning ? "Reasoning Model" : "Non-reasoning Model",
		api: "anthropic-messages",
		provider: "anthropic",
		baseUrl: "https://api.anthropic.com",
		reasoning,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 200000,
		maxTokens,
		...(compat ? { compat } : {}),
	};
}

const mockSummaryResponse: AssistantMessage = {
	role: "assistant",
	content: [{ type: "text", text: "## Goal\nTest summary" }],
	api: "anthropic-messages",
	provider: "anthropic",
	model: "claude-sonnet-4-5",
	usage: {
		input: 10,
		output: 10,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens: 20,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	},
	stopReason: "stop",
	timestamp: Date.now(),
};

const mockToolCallResponse: AssistantMessage = {
	...mockSummaryResponse,
	content: [{ type: "toolCall", id: "tool-call-1", name: "read", arguments: { path: "README.md" } }],
	stopReason: "toolUse",
};

const messages: AgentMessage[] = [{ role: "user", content: "Summarize this.", timestamp: Date.now() }];

describe("generateSummary reasoning options", () => {
	beforeEach(() => {
		completeSimpleMock.mockReset();
		completeSimpleMock.mockResolvedValue(mockSummaryResponse);
	});

	const gptModel = {
		...createModel(false),
		id: "gpt-6.1-sol",
		api: "openai-responses",
		provider: "doumi",
	} as Model<any>;

	function replayPreparation(): CompactionPreparation {
		const prefix: AgentMessage[] = [
			{ role: "system", content: "original system", timestamp: 0 },
			{ role: "user", content: "history marker", timestamp: 1 },
			mockSummaryResponse,
			{ role: "user", content: "turn marker", timestamp: 2 },
			{ ...mockSummaryResponse, content: [{ type: "text", text: "retained marker" }] },
		];
		const preparation = prepareCompaction(
			prefix.map((message, index) => ({
				type: "message",
				message,
				id: String(index),
				parentId: index ? String(index - 1) : null,
				timestamp: new Date(index).toISOString(),
			})),
			{ enabled: true, reserveTokens: 2000, keepRecentTokens: 1 },
		);
		if (!preparation?.isSplitTurn) throw new Error("Expected a split turn");
		return preparation;
	}

	function replay(preparation: CompactionPreparation) {
		return compact(
			preparation,
			gptModel,
			undefined,
			undefined,
			"focus marker",
			undefined,
			undefined,
			undefined,
			undefined,
			undefined,
			undefined,
			"gpt-compaction-session",
		);
	}

	it("replays the full GPT history once and keeps the split boundary in the final instruction", async () => {
		const preparation = replayPreparation();
		const text = "## Goal\ncheckpoint\n\n---\n\n**Turn Context (split turn):**\n\n## Original Request\ncurrent";
		completeSimpleMock.mockResolvedValueOnce({ ...mockSummaryResponse, content: [{ type: "text", text }] });
		const result = await replay(preparation);
		expect(result.summary).toBe(text);
		expect(result.usage).toEqual(mockSummaryResponse.usage);
		expect(result.firstKeptEntryId).toBe("4");
		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
		const context: TranscriptContext = completeSimpleMock.mock.calls[0][1];
		expect(context.messages.slice(0, -1)).toEqual([
			...preparation.cacheContextMessages!,
			...preparation.cacheRetainedMessages!,
		]);
		const payload = JSON.stringify(context.messages);
		for (const marker of ["history marker", "turn marker", "focus marker", "**Turn Context (split turn):**"]) {
			expect(payload.split(marker)).toHaveLength(2);
		}
		expect(payload.split("retained marker")).toHaveLength(2);
		expect(payload).toContain("starting with assistant, including 0 user messages");
		expect(result.summary).not.toContain("retained marker");
		expect(completeSimpleMock.mock.calls[0][2].cacheRetention).toBeUndefined();
		expect(completeSimpleMock.mock.calls[0][2]).toMatchObject({
			sessionId: "gpt-compaction-session",
			disableContinuation: true,
			toolChoice: "none",
		});
	});

	it("omits the retained tail when GPT needs the reserved context for the checkpoint", async () => {
		const preparation = replayPreparation();
		preparation.tokensBefore = gptModel.contextWindow - 100;
		await replay(preparation);
		const context: TranscriptContext = completeSimpleMock.mock.calls[0][1];
		expect(context.messages.slice(0, -1)).toEqual(preparation.cacheContextMessages);
		expect(JSON.stringify(context.messages)).not.toContain("retained marker");
		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
	});

	it("updates the GPT checkpoint once and keeps the requested handoff structure", async () => {
		const preparation = replayPreparation();
		preparation.previousSummary = "previous marker";
		preparation.cacheContextMessages = [
			{ role: "compactionSummary", summary: "previous marker", tokensBefore: 100, timestamp: 0 },
			...preparation.messagesToSummarize,
			...preparation.turnPrefixMessages,
		];
		await replay(preparation);
		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
		const context: TranscriptContext = completeSimpleMock.mock.calls[0][1];
		const instruction = JSON.stringify(context.messages.at(-1));
		expect(instruction).not.toContain("PRESERVE all existing information");
		expect(instruction).toContain("Rewrite the earlier checkpoint");
		expect(instruction).toContain("under 2,000 tokens total");
		expect(completeSimpleMock.mock.calls[0][2]).not.toHaveProperty("maxTokens");
		for (const heading of [
			"## Goal",
			"### Blocked",
			"## Critical Context",
			"**Turn Context (split turn):**",
			"focus marker",
		]) {
			expect(instruction).toContain(heading);
		}
		expect(JSON.stringify(context.messages).split("previous marker")).toHaveLength(2);
	});

	it("keeps the original update policy outside GPT session replay", async () => {
		await generateSummary(
			messages,
			gptModel,
			undefined,
			undefined,
			undefined,
			undefined,
			undefined,
			"old checkpoint",
		);
		const context: TranscriptContext = completeSimpleMock.mock.calls[0][1];
		const instruction = JSON.stringify(context.messages.at(-1));
		expect(instruction).toContain("PRESERVE all existing information");
		expect(instruction).not.toContain("under 2,000 tokens total");
	});

	it("replays an existing checkpoint once and preserves it when only the turn is new", async () => {
		const preparation = replayPreparation();
		preparation.previousSummary = "previous marker";
		preparation.messagesToSummarize = [];
		preparation.cacheContextMessages = [
			{ role: "compactionSummary", summary: "previous marker", tokensBefore: 100, timestamp: 0 },
			...preparation.turnPrefixMessages,
		];
		const result = await replay(preparation);
		expect(result.summary).toContain("previous marker\n\n---\n\n**Turn Context (split turn):**");
		expect(JSON.stringify(completeSimpleMock.mock.calls[0][1]).split("previous marker")).toHaveLength(2);
	});

	it("rejects a blank GPT replay before adding the previous checkpoint or file lists", async () => {
		const preparation = replayPreparation();
		preparation.previousSummary = "previous marker";
		preparation.messagesToSummarize = [];
		completeSimpleMock.mockResolvedValueOnce({ ...mockSummaryResponse, content: [{ type: "text", text: " \n" }] });
		await expect(replay(preparation)).rejects.toThrow("empty checkpoint");
		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
	});

	it("rejects an unexpected tool call without sending another summary", async () => {
		completeSimpleMock.mockResolvedValueOnce(mockToolCallResponse);
		await expect(replay(replayPreparation())).rejects.toThrow("attempted to call a tool");
		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
	});

	it("keeps standalone GPT summaries uncached even with a routing ID", async () => {
		await completeSummarization(gptModel, normalizeContext({ messages: [] }), { sessionId: "standalone" });
		const options = completeSimpleMock.mock.calls[0][2];
		expect(options.cacheRetention).toBe("none");
		expect(options.disableContinuation).toBeUndefined();
		expect(options.toolChoice).toBeUndefined();
	});

	it("uses the provided thinking level for reasoning-capable models", async () => {
		const result = await generateSummaryWithUsage(
			messages,
			createModel(true),
			undefined,
			"test-key",
			undefined,
			undefined,
			undefined,
			undefined,
			"medium",
		);

		expect(result.text).toBe("## Goal\nTest summary");
		expect(result.usage).toEqual(mockSummaryResponse.usage);

		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
		expect(completeSimpleMock.mock.calls[0][2]).toMatchObject({
			reasoning: "medium",
			apiKey: "test-key",
		});
	});

	it("preserves the string result from generateSummary", async () => {
		await expect(generateSummary(messages, createModel(false), undefined, "test-key")).resolves.toBe(
			"## Goal\nTest summary",
		);
	});

	it("uses fresh routing sessions without prompt caching", async () => {
		await generateSummary(messages, createModel(false), undefined, "test-key");
		await generateSummary(messages, createModel(false), undefined, "test-key");

		const requestOptions = completeSimpleMock.mock.calls.map((call) => call[2]);
		expect(requestOptions).toHaveLength(2);
		expect(requestOptions.every((options) => options?.cacheRetention === "none")).toBe(true);

		const sessionIds = requestOptions.map((options) => options?.sessionId);
		expect(sessionIds[0]).not.toBe(sessionIds[1]);
	});

	it("honors caller-supplied routing session and tool choice without prompt caching", async () => {
		await completeSummarization(createModel(false), normalizeContext({ systemPrompt: "Summarize", messages: [] }), {
			sessionId: "current-routing-session",
			cacheRetention: "long",
			toolChoice: "auto",
		});

		expect(completeSimpleMock.mock.calls[0][2]).toMatchObject({
			sessionId: "current-routing-session",
			cacheRetention: "none",
			toolChoice: "auto",
		});
	});

	it("preserves the previous summary without an empty history request for a split turn", async () => {
		const preparation: CompactionPreparation = {
			firstKeptEntryId: "entry-keep",
			messagesToSummarize: [],
			turnPrefixMessages: messages,
			isSplitTurn: true,
			tokensBefore: 100,
			previousSummary: "previous checkpoint",
			fileOps: { read: new Set(), written: new Set(), edited: new Set() },
			settings: { enabled: true, reserveTokens: 2000, keepRecentTokens: 20 },
		};

		const result = await compact(preparation, createModel(false), "test-key");

		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
		expect(result.summary).toContain("previous checkpoint");
		const requestContext = completeSimpleMock.mock.calls[0][1] as TranscriptContext;
		const prompt = JSON.stringify(requestContext.messages);
		// Regression test for #9652: clear boundaries and continuation wording avoid the reasoning-extraction false positive.
		expect(prompt).toContain("# Conversation\\n[User]: Summarize this.");
		expect(prompt).toContain("# Instructions\\nThe messages above are earlier context from an ongoing conversation.");
	});

	it("applies custom instructions to the turn prefix summary of a split turn", async () => {
		// Regression test for #11058
		const preparation: CompactionPreparation = {
			firstKeptEntryId: "entry-keep",
			messagesToSummarize: [],
			turnPrefixMessages: messages,
			isSplitTurn: true,
			tokensBefore: 100,
			previousSummary: "previous checkpoint",
			fileOps: { read: new Set(), written: new Set(), edited: new Set() },
			settings: { enabled: true, reserveTokens: 2000, keepRecentTokens: 20 },
		};

		await compact(preparation, createModel(false), "test-key", undefined, "keep migration decisions");

		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
		const requestContext = completeSimpleMock.mock.calls[0][1] as TranscriptContext;
		expect(JSON.stringify(requestContext.messages)).toContain("Additional focus: keep migration decisions");
	});

	it("rejects tool calls from conversation summaries", async () => {
		completeSimpleMock.mockResolvedValueOnce(mockToolCallResponse);

		await expect(generateSummaryWithUsage(messages, createModel(false), undefined, "test-key")).rejects.toThrow(
			"Summarization attempted to call a tool",
		);
	});

	it("rejects tool calls from split-turn summaries", async () => {
		completeSimpleMock.mockResolvedValueOnce(mockToolCallResponse);
		const preparation: CompactionPreparation = {
			firstKeptEntryId: "entry-keep",
			messagesToSummarize: [],
			turnPrefixMessages: messages,
			isSplitTurn: true,
			tokensBefore: 100,
			fileOps: { read: new Set(), written: new Set(), edited: new Set() },
			settings: { enabled: true, reserveTokens: 2000, keepRecentTokens: 20 },
		};

		await expect(compact(preparation, createModel(false), "test-key")).rejects.toThrow(
			"Turn prefix summarization attempted to call a tool",
		);
	});

	it("rejects a length-limited history summary", async () => {
		completeSimpleMock.mockResolvedValueOnce({
			...mockSummaryResponse,
			stopReason: "length",
			content: [{ type: "text", text: "partial" }],
		});

		await expect(generateSummaryWithUsage(messages, createModel(false), undefined, "test-key")).rejects.toThrow(
			"generation hit the token cap",
		);
	});

	it("rejects a length-limited split-turn summary", async () => {
		completeSimpleMock.mockResolvedValueOnce({
			...mockSummaryResponse,
			stopReason: "length",
			content: [{ type: "text", text: "partial" }],
		});
		const preparation: CompactionPreparation = {
			firstKeptEntryId: "entry-keep",
			messagesToSummarize: [],
			turnPrefixMessages: messages,
			isSplitTurn: true,
			tokensBefore: 100,
			fileOps: { read: new Set(), written: new Set(), edited: new Set() },
			settings: { enabled: true, reserveTokens: 2000, keepRecentTokens: 20 },
		};

		await expect(compact(preparation, createModel(false), "test-key")).rejects.toThrow(
			"generation hit the token cap",
		);
	});

	it("does not set reasoning when thinking is off", async () => {
		await generateSummary(
			messages,
			createModel(true),
			undefined,
			"test-key",
			undefined,
			undefined,
			undefined,
			undefined,
			"off",
		);

		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
		expect(completeSimpleMock.mock.calls[0][2]).toMatchObject({
			apiKey: "test-key",
		});
		expect(completeSimpleMock.mock.calls[0][2]).not.toHaveProperty("reasoning");
	});

	it("does not set reasoning for non-reasoning models", async () => {
		await generateSummary(
			messages,
			createModel(false),
			undefined,
			"test-key",
			undefined,
			undefined,
			undefined,
			undefined,
			"medium",
		);

		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
		expect(completeSimpleMock.mock.calls[0][2]).toMatchObject({
			apiKey: "test-key",
		});
		expect(completeSimpleMock.mock.calls[0][2]).not.toHaveProperty("reasoning");
	});

	it("leaves Anthropic refusal fallback handling to pi-ai model metadata", async () => {
		await generateSummary(
			messages,
			createModel(true, 8192, {
				allowedFallbackModels: [
					{
						provider: "anthropic",
						model: "claude-opus-4-8",
						cost: { input: 5, output: 25, cacheRead: 0.5, cacheWrite: 6.25 },
					},
				],
			}),
			undefined,
			"test-key",
		);

		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
		expect(completeSimpleMock.mock.calls[0][2]).not.toHaveProperty("refusalFallbacks");
	});

	it("does not set Anthropic refusal fallback for models without allowed fallback targets", async () => {
		await generateSummary(messages, createModel(true), undefined, "test-key");

		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
		expect(completeSimpleMock.mock.calls[0][2]).not.toHaveProperty("refusalFallbacks");
	});

	it("combines usage from split-turn summaries", async () => {
		const preparation: CompactionPreparation = {
			firstKeptEntryId: "entry-keep",
			messagesToSummarize: messages,
			turnPrefixMessages: messages,
			isSplitTurn: true,
			tokensBefore: 600000,
			fileOps: { read: new Set(), written: new Set(), edited: new Set() },
			settings: { enabled: true, reserveTokens: 16384, keepRecentTokens: 20000 },
		};

		const result = await compact(preparation, createModel(false), "test-key");

		expect(result.usage).toEqual({
			...mockSummaryResponse.usage,
			input: 20,
			output: 20,
			totalTokens: 40,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0, totalFromProvider: false },
		});
	});
});
