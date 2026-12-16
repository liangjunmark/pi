import type { AgentMessage } from "@earendil-works/pi-agent-core";
import {
	type AssistantMessage,
	collapseSystemMessages,
	type Model,
	normalizeContext,
	type TranscriptContext,
} from "@earendil-works/pi-ai";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
	type CompactionPreparation,
	compact,
	completeSummarization,
	generateSummary,
	generateSummaryWithUsage,
	getCompactionReplayPolicy,
	prepareCompaction,
} from "../src/core/compaction/index.ts";
import { convertToLlm } from "../src/core/messages.ts";
import { SessionManager } from "../src/core/session-manager.ts";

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

	it.each([0, 1])("keeps GPT prompt and tools %i tokens above the full replay limit", async (over) => {
		const preparation = replayPreparation();
		const prefix = preparation.cacheContextMessages!;
		const tail = preparation.cacheRetainedMessages!;
		const tool = { name: "read", description: "Read a file", parameters: { type: "object" } };
		const update: AgentMessage = {
			role: "system",
			content: "",
			sections: { model: "Flash" },
			toolsAdded: [tool],
			timestamp: 4,
		};
		const switchBack: AgentMessage = {
			role: "system",
			content: "extra instructions",
			sections: { model: "GPT" },
			toolsRemoved: [{ name: "read" }],
			toolsAdded: [{ ...tool, name: "edit" }],
			timestamp: 6,
		};
		tail.push(
			update,
			mockToolCallResponse,
			{
				role: "toolResult",
				toolName: "read",
				toolCallId: "tool-call-1",
				content: [{ type: "text", text: "retained result" }],
				isError: false,
				timestamp: 5,
			},
			switchBack,
		);
		preparation.tokensBefore = gptModel.contextWindow - 16384 + over;
		const transcript = [...prefix, ...tail];
		const ordinary = collapseSystemMessages(normalizeContext({ messages: convertToLlm(transcript) }));
		const result = await replay(preparation);
		expect(result.firstKeptEntryId).toBe("4");
		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
		const context: TranscriptContext = completeSimpleMock.mock.calls[0][1];
		expect(collapseSystemMessages(context).messages.slice(0, -1)).toEqual(
			ordinary.messages.slice(0, over ? prefix.length : undefined),
		);
		expect(context.messages.slice(0, -1)).toEqual(over ? [...prefix, update, switchBack] : transcript);
		expect(JSON.stringify(context.messages.at(-1)).includes("are retained verbatim")).toBe(over === 0);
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

describe("compaction replay policy", () => {
	const flash = {
		...createModel(true),
		id: "deepseek-flash",
		api: "openai-responses",
		provider: "cc-switch-deep-seek",
	} as Model<any>;

	it("matches GPT and the tested Flash provider/model/API combination", () => {
		expect(
			getCompactionReplayPolicy({
				...flash,
				id: "gpt-6.1-sol",
				provider: "any-provider",
				api: "anthropic-messages",
			}),
		).toBe("gpt");
		expect(getCompactionReplayPolicy(flash)).toBe("deepseek-flash");
		for (const wrong of [
			{ ...flash, provider: "other-provider" },
			{ ...flash, id: "deepseek-chat" },
			{ ...flash, api: "anthropic-messages" },
		]) {
			expect(getCompactionReplayPolicy(wrong)).toBe("standard");
		}
	});
});

describe("Claude session replay", () => {
	const model = { ...createModel(true), provider: "doumi-copy", id: "claude-haiku-5-5", contextWindow: 32000 };
	const response: AssistantMessage = { ...mockSummaryResponse, provider: model.provider, model: model.id };
	const call: AssistantMessage = {
		...response,
		stopReason: "toolUse",
		content: [{ type: "toolCall", id: "toolu_27", name: "read", arguments: {} }],
	};
	const result: AgentMessage = {
		role: "toolResult",
		toolCallId: "toolu_27",
		toolName: "read",
		isError: false,
		timestamp: 2,
		content: [{ type: "text", text: `${"report ".repeat(400)}E_LILAC_942` }],
	};
	const update: AgentMessage = { role: "system", content: "updated system", timestamp: 4 };
	const tail: AgentMessage[] = [response, update, { role: "user", content: "RAVEN-336", timestamp: 5 }];
	const turn = "## Original Request\nReview\n## Progress So Far\nBlocked\n## Context Needed to Continue\nE_LILAC_942";
	const both = `## Goal\nReview\n\n---\n\n**Turn Context (split turn):**\n\n${turn}`;

	function replay(history: AgentMessage[], answer: string | AssistantMessage) {
		const prefix = [...messages, call, result];
		const preparation: CompactionPreparation = {
			firstKeptEntryId: "keep",
			messagesToSummarize: history,
			turnPrefixMessages: prefix,
			isSplitTurn: true,
			cacheContextMessages: [...history, ...prefix],
			cacheRetainedMessages: tail,
			tokensBefore: 1200,
			previousSummary: history.length ? undefined : "prior checkpoint",
			fileOps: { read: new Set(), written: new Set(), edited: new Set() },
			settings: { enabled: true, reserveTokens: 16384, keepRecentTokens: 1 },
		};
		completeSimpleMock
			.mockReset()
			.mockResolvedValue(
				typeof answer === "string" ? { ...response, content: [{ type: "text", text: answer }] } : answer,
			);
		return compact(
			preparation,
			model,
			undefined,
			undefined,
			undefined,
			undefined,
			"medium",
			undefined,
			undefined,
			undefined,
			undefined,
			"claude-session",
			(input) => {
				expect(input).toEqual([...history, ...prefix]);
				return structuredClone(convertToLlm(input));
			},
		);
	}

	it("keeps the tool result but excludes later tasks before conversion", async () => {
		expect(getCompactionReplayPolicy(model)).toBe("claude");
		expect(getCompactionReplayPolicy({ ...model, api: "openai-responses" })).toBe("standard");
		const out = await replay([...messages, response], both);
		expect(out.firstKeptEntryId).toBe("keep");
		expect(out.summary).toBe(both);
		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
		const [actual, context, options] = completeSimpleMock.mock.calls[0];
		expect(actual).toBe(model);
		expect(options).toMatchObject({ sessionId: "claude-session", reasoning: "medium", disableContinuation: true });
		expect(options.toolChoice).toBe("none");
		expect(options.cacheRetention).toBeUndefined();
		expect(context.messages.slice(-3, -1)).toEqual([call, result]);
		expect(context.messages.at(-1).content[0].text).toContain("Do not call tools.");
	});

	it("rejects a tool call without retrying if the provider ignores tool choice", async () => {
		await expect(replay([...messages, response], call)).rejects.toThrow("Summarization attempted to call a tool");
		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
		expect(completeSimpleMock.mock.calls[0][2].toolChoice).toBe("none");
	});

	it("uses historical prompt and tools for Haiku replay but the latest state for continuation", async () => {
		const session = SessionManager.inMemory();
		const tool = { name: "read", description: "Read", parameters: { type: "object" } };
		const initial: AgentMessage = { role: "system", content: "initial", toolsAdded: [tool], timestamp: 0 };
		session.appendMessage(initial);
		session.appendMessage({ role: "user", content: "Earlier task", timestamp: 1 });
		session.appendMessage(response);
		const kept = session.appendMessage({ role: "user", content: "RAVEN-336".repeat(100), timestamp: 3 });
		session.appendMessage({ ...update, toolsRemoved: [{ name: "read" }], toolsAdded: [{ ...tool, name: "edit" }] });
		session.appendMessage(response);
		const current = () =>
			collapseSystemMessages(normalizeContext({ messages: convertToLlm(session.buildSessionContext().messages) }))
				.messages;
		const before = current();
		const preparation = prepareCompaction(session.getBranch(), {
			enabled: true,
			reserveTokens: 16384,
			keepRecentTokens: 100,
		});
		if (!preparation) throw new Error("Expected a preparation");
		completeSimpleMock.mockReset().mockResolvedValue(response);
		const out = await compact(
			preparation,
			model,
			undefined,
			undefined,
			undefined,
			undefined,
			"medium",
			undefined,
			undefined,
			undefined,
			undefined,
			"claude-session",
		);
		expect(out.firstKeptEntryId).toBe(kept);
		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
		const context: TranscriptContext = completeSimpleMock.mock.calls[0][1];
		expect(context.messages.slice(0, -1)).toEqual([initial, ...before.slice(1, 3)]);
		session.appendCompaction(out.summary, out.firstKeptEntryId, out.tokensBefore);
		const after = current();
		// The persisted system snapshot is timestamped at compaction.
		expect(after[0]).toEqual({ ...before[0], timestamp: after[0].timestamp });
		expect(after[0]).toMatchObject({ content: "initial\n\nupdated system", toolsAdded: [{ name: "edit" }] });
		expect(after.slice(2)).toEqual(before.slice(3));
	});

	it("keeps an existing checkpoint when only the turn is new", async () => {
		const out = await replay([], turn);
		expect(out.summary).toBe(`prior checkpoint\n\n---\n\n**Turn Context (split turn):**\n\n${turn}`);
	});

	it("rejects a generic summary without a split-turn handoff", async () => {
		await expect(
			replay([...messages, response], "## Goal\nReview\n## Progress\nRAVEN-336\n## Critical Context\nBlocked"),
		).rejects.toThrow("incomplete split-turn checkpoint");
		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
	});
});

describe("DeepSeek Flash session replay", () => {
	const flashModel = {
		...createModel(true),
		id: "deepseek-flash",
		name: "DeepSeek Flash",
		api: "openai-responses",
		provider: "cc-switch-deep-seek",
	} as Model<any>;
	const uniqueAssistantText =
		'Finish the migration review for batch 7. Keep the JSON "quoted" path C:\\tmp\\report and the 中文 marker intact.';

	beforeEach(() => {
		completeSimpleMock.mockReset();
		completeSimpleMock.mockResolvedValue(mockSummaryResponse);
	});

	function entry(message: AgentMessage, index: number) {
		return {
			type: "message" as const,
			message,
			id: String(index),
			parentId: index ? String(index - 1) : null,
			timestamp: new Date(index).toISOString(),
		};
	}

	function flashPreparation(options?: {
		lastAssistant?: AgentMessage;
		earlierMessages?: AgentMessage[];
		retained?: AgentMessage[];
	}): CompactionPreparation {
		const prefix: AgentMessage[] = [
			{ role: "system", content: "original system", timestamp: 0 },
			{ role: "user", content: "history marker", timestamp: 1 },
			...(options?.earlierMessages ?? []),
			options?.lastAssistant ?? {
				...mockSummaryResponse,
				content: [{ type: "text", text: uniqueAssistantText }],
				timestamp: 2,
			},
			...(options?.retained ?? [{ role: "user", content: "Now continue with the retained task.", timestamp: 3 }]),
		];
		const preparation = prepareCompaction(prefix.map(entry), {
			enabled: true,
			reserveTokens: 2000,
			keepRecentTokens: 1,
		});
		if (!preparation) throw new Error("Expected a preparation");
		return preparation;
	}

	function replayFlash(preparation: CompactionPreparation, sessionId = "flash-session") {
		return compact(
			preparation,
			flashModel,
			undefined,
			undefined,
			"focus marker",
			undefined,
			"high",
			undefined,
			undefined,
			undefined,
			undefined,
			sessionId,
		);
	}

	function instructionAtCall(index = 0): string {
		const context: TranscriptContext = completeSimpleMock.mock.calls[index][1];
		const content = context.messages.at(-1)?.content;
		if (!Array.isArray(content)) throw new Error("Expected content blocks");
		return content
			.filter((block) => block.type === "text")
			.map((block) => block.text)
			.join("");
	}

	it("replays full Flash history once and locates the cut with an escaped suffix in the final instruction", async () => {
		const preparation = flashPreparation();
		const result = await replayFlash(preparation);
		expect(result.summary).toBe("## Goal\nTest summary");
		expect(result.firstKeptEntryId).toBe(preparation.firstKeptEntryId);
		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
		const context: TranscriptContext = completeSimpleMock.mock.calls[0][1];
		expect(context.messages.slice(0, -1)).toEqual([
			...preparation.cacheContextMessages!,
			...preparation.cacheRetainedMessages!,
		]);
		const instruction = instructionAtCall();
		const suffix = Array.from(uniqueAssistantText).slice(-100).join("");
		expect(instruction).toContain(
			`STOP at the end of the last assistant message ending with ${JSON.stringify(suffix)}.`,
		);
		expect(instruction).toContain("Use short bullets. Do not reconstruct logs or calculate totals.");
		expect(instruction).toContain("Additional focus: focus marker");
		expect(instruction).not.toContain("are retained verbatim");
		expect(JSON.stringify(context.messages).split("Now continue with the retained task.")).toHaveLength(2);
		expect(instruction).toContain("Do not call tools.");
		expect(completeSimpleMock.mock.calls[0][2]).not.toHaveProperty("toolChoice");
		expect(completeSimpleMock.mock.calls[0][2]).toMatchObject({
			sessionId: "flash-session",
			disableContinuation: true,
			reasoning: "high",
		});
		expect(completeSimpleMock.mock.calls[0][2].cacheRetention).toBeUndefined();
	});

	it("accepts user text blocks as a locator without splitting Unicode", async () => {
		const userText = `Handle the invoice reconciliation carefully. Keep this tail marker 甲乙😀 intact.`;
		const preparation = flashPreparation({
			lastAssistant: { role: "user", content: [{ type: "text", text: userText }], timestamp: 2 },
			retained: [{ ...mockSummaryResponse, content: [{ type: "text", text: "retained response" }], timestamp: 3 }],
		});
		await replayFlash(preparation);
		const instruction = instructionAtCall();
		expect(instruction).toContain(`last user message ending with ${JSON.stringify(userText)}.`);
		expect(instruction).toContain("甲乙😀");
	});

	it("omits the retained tail for short, multiline, duplicate, or non-text cut points", async () => {
		const cases: Array<{ preparation: CompactionPreparation; name: string }> = [
			{
				name: "short generic response",
				preparation: flashPreparation({
					lastAssistant: { ...mockSummaryResponse, content: [{ type: "text", text: "OK" }] },
				}),
			},
			{
				name: "fewer than 24 Unicode code points",
				preparation: flashPreparation({
					lastAssistant: { role: "user", content: "\u{20000}".repeat(23), timestamp: 2 },
				}),
			},
			{
				name: "aborted assistant omitted by the provider",
				preparation: flashPreparation({
					lastAssistant: {
						...mockSummaryResponse,
						stopReason: "aborted",
						content: [{ type: "text", text: uniqueAssistantText }],
					},
				}),
			},
			{
				name: "whitespace-only response",
				preparation: flashPreparation({
					lastAssistant: { ...mockSummaryResponse, content: [{ type: "text", text: "   \n   " }] },
				}),
			},
			{
				name: "multiline suffix",
				preparation: flashPreparation({
					lastAssistant: {
						...mockSummaryResponse,
						content: [
							{ type: "text", text: "First line with enough detail\nSecond line also long enough to quote" },
						],
					},
				}),
			},
			{
				name: "duplicate assistant suffix",
				preparation: flashPreparation({
					earlierMessages: [
						{
							...mockSummaryResponse,
							content: [{ type: "text", text: `Earlier ${uniqueAssistantText}` }],
							timestamp: 1.5,
						},
					],
				}),
			},
			{
				name: "image-only user message",
				preparation: flashPreparation({
					lastAssistant: {
						role: "user",
						content: [{ type: "image", data: "AA==", mimeType: "image/png" }],
						timestamp: 2,
					},
				}),
			},
			{
				name: "thinking-only assistant message",
				preparation: flashPreparation({
					lastAssistant: {
						...mockSummaryResponse,
						content: [{ type: "thinking", thinking: "private reasoning should not be quoted" }],
					},
				}),
			},
			{
				name: "assistant text with tool call",
				preparation: flashPreparation({
					lastAssistant: {
						...mockSummaryResponse,
						content: [
							{ type: "text", text: uniqueAssistantText },
							{ type: "toolCall", id: "call-1", name: "read", arguments: { path: "README.md" } },
						],
					},
				}),
			},
		];
		for (const { preparation, name } of cases) {
			completeSimpleMock.mockClear();
			const result = await replayFlash(preparation);
			const instruction = instructionAtCall();
			expect(instruction, name).not.toContain("messages before this instruction");
			expect(instruction, name).not.toContain("STOP at the end of the last");
			expect(instruction, name).toContain("Do not call tools.");
			expect(completeSimpleMock.mock.calls[0][1].messages.slice(0, -1), name).toEqual(
				preparation.cacheContextMessages,
			);
			expect(result.firstKeptEntryId, name).toBe(preparation.firstKeptEntryId);
			expect(completeSimpleMock).toHaveBeenCalledTimes(1);
		}
	});

	it("does not quote a tool result or cross it to find an earlier assistant message", async () => {
		const toolCall: AgentMessage = {
			...mockSummaryResponse,
			content: [{ type: "toolCall", id: "call-1", name: "read", arguments: { path: "README.md" } }],
			stopReason: "toolUse",
			timestamp: 2,
		};
		const toolResult: AgentMessage = {
			role: "toolResult",
			toolCallId: "call-1",
			toolName: "read",
			content: [{ type: "text", text: uniqueAssistantText }],
			isError: false,
			timestamp: 2.5,
		};
		const preparation = flashPreparation({
			earlierMessages: [toolCall],
			lastAssistant: toolResult,
			retained: [{ ...mockSummaryResponse, content: [{ type: "text", text: "retained response" }], timestamp: 3 }],
		});
		const result = await replayFlash(preparation);
		expect(result.firstKeptEntryId).toBe(preparation.firstKeptEntryId);
		expect(instructionAtCall()).not.toContain("STOP at the end of the last");
		expect(instructionAtCall()).not.toContain("messages before this instruction");
		expect(instructionAtCall()).not.toContain(uniqueAssistantText);
		expect(instructionAtCall()).toContain("## Original Request");
		const context: TranscriptContext = completeSimpleMock.mock.calls[0][1];
		expect(context.messages.slice(-3, -1)).toEqual([toolCall, toolResult]);
		expect(context.messages.slice(0, -1)).toEqual(preparation.cacheContextMessages);
	});

	it.each(["tool result", "duplicate suffix", "window limit", "full replay"])(
		"preserves the ordinary Flash prompt and tools after a model switch in the retained tail (%s)",
		async (scenario) => {
			const tool = { name: "read", description: "Read a file", parameters: { type: "object" } };
			const history: AgentMessage[] = [
				{
					role: "system",
					content: "base",
					sections: { model: "GPT", old: "remove" },
					toolsAdded: [tool],
					timestamp: 0,
				},
				{ role: "user", content: "history", timestamp: 1 },
				mockToolCallResponse,
				{
					role: "toolResult",
					toolCallId: "tool-call-1",
					toolName: "read",
					content: [{ type: "text", text: "done" }],
					isError: false,
					timestamp: 3,
				},
			];
			const boundary: AssistantMessage = {
				...mockSummaryResponse,
				content: [{ type: "text", text: uniqueAssistantText }],
			};
			if (scenario !== "tool result") history.push(boundary);
			const update: AgentMessage = {
				role: "system",
				content: "",
				sections: { model: "Flash", old: null },
				toolsRemoved: [{ name: "read" }],
				timestamp: 5,
			};
			const tools: AgentMessage = {
				role: "system",
				content: "extra instructions",
				toolsAdded: [{ ...tool, name: "edit" }],
				timestamp: 6,
			};
			const tail: AgentMessage[] = [
				{ role: "user", content: "retained only".repeat(200), timestamp: 4 },
				update,
				scenario === "duplicate suffix" ? boundary : mockSummaryResponse,
				tools,
				{ role: "user", content: "continue", timestamp: 7 },
			];
			const transcript = [...history, ...tail];
			const preparation = prepareCompaction(transcript.map(entry), {
				enabled: true,
				reserveTokens: 2000,
				keepRecentTokens: 500,
			});
			if (!preparation) throw new Error("Expected a preparation");
			expect(preparation.cacheRetainedMessages).toEqual(tail);
			if (scenario === "window limit") preparation.tokensBefore = flashModel.contextWindow - 100;
			const result = await replayFlash(preparation);
			expect(result.firstKeptEntryId).toBe(String(history.length));
			expect(completeSimpleMock).toHaveBeenCalledTimes(1);
			const context: TranscriptContext = completeSimpleMock.mock.calls[0][1];
			const ordinary = collapseSystemMessages(normalizeContext({ messages: convertToLlm(transcript) }));
			const replay = collapseSystemMessages(context).messages.slice(0, -1);
			expect(replay).toEqual(ordinary.messages.slice(0, scenario === "full replay" ? undefined : history.length));
			expect(context.messages.slice(0, -1)).toEqual(
				scenario === "full replay" ? transcript : [...history, update, tools],
			);
			expect(instructionAtCall().includes("STOP at the end")).toBe(scenario === "full replay");
			expect(instructionAtCall()).not.toContain("are retained verbatim");
		},
	);

	it.each(["boundary", "retained", "inserted"])(
		"does not quote an unconfirmed boundary after conversion changes %s",
		async (change) => {
			const preparation = flashPreparation();
			let conversions = 0;
			await compact(
				preparation,
				flashModel,
				undefined,
				undefined,
				undefined,
				undefined,
				undefined,
				undefined,
				undefined,
				undefined,
				undefined,
				"flash-session",
				async (messages) => {
					conversions++;
					const converted = convertToLlm(structuredClone(messages));
					if (change === "inserted") converted.push({ role: "user", content: "added", timestamp: 4 });
					else if (change === "retained") converted.at(-1)!.content = [{ type: "text", text: "edited" }];
					else
						converted.at(-2)!.content = [
							{ type: "text", text: "Different assistant text after transformation." },
						];
					return converted;
				},
			);
			expect(conversions).toBe(1);
			expect(instructionAtCall()).not.toContain("STOP at the end of the last");
			expect(instructionAtCall()).toContain("The last 1 messages before this instruction");
		},
	);

	it("rewrites an existing Flash checkpoint once without the old update policy", async () => {
		const preparation = flashPreparation();
		const lastMessage: AgentMessage = {
			role: "user",
			content: [{ type: "text", text: uniqueAssistantText }],
			timestamp: 1,
		};
		preparation.previousSummary = "previous marker";
		preparation.cacheContextMessages = [
			{ role: "compactionSummary", summary: "previous marker", tokensBefore: 100, timestamp: 0 },
			lastMessage,
		];
		await replayFlash(preparation);
		expect(completeSimpleMock).toHaveBeenCalledTimes(1);
		const instruction = instructionAtCall();
		expect(instruction).toContain("Rewrite the earlier checkpoint");
		expect(instruction).not.toContain("PRESERVE all existing information");
		expect(instruction).toContain("last user message ending with");
		expect(JSON.stringify(completeSimpleMock.mock.calls[0][1]).split("previous marker")).toHaveLength(2);
	});

	it("keeps the retained tail at the exact window threshold and drops it with its locator above it", async () => {
		const equality = flashPreparation();
		equality.tokensBefore = flashModel.contextWindow - Math.max(equality.settings.reserveTokens, 16384);
		await replayFlash(equality);
		expect(instructionAtCall()).toContain("STOP at the end of the last assistant message");
		let context: TranscriptContext = completeSimpleMock.mock.calls[0][1];
		expect(context.messages.slice(0, -1)).toEqual([
			...equality.cacheContextMessages!,
			...equality.cacheRetainedMessages!,
		]);

		completeSimpleMock.mockClear();
		const over = flashPreparation();
		over.tokensBefore = equality.tokensBefore + 1;
		await replayFlash(over);
		expect(instructionAtCall()).not.toContain("STOP at the end of the last");
		expect(instructionAtCall()).not.toContain("messages before this instruction");
		context = completeSimpleMock.mock.calls[0][1];
		expect(context.messages.slice(0, -1)).toEqual(over.cacheContextMessages);
		expect(JSON.stringify(context.messages)).not.toContain("Now continue with the retained task.");
	});

	it("keeps unmatched models, missing session routing, and standalone summaries on the original path", async () => {
		const preparation = flashPreparation();
		for (const wrongModel of [
			{ ...flashModel, provider: "other-provider" },
			{ ...flashModel, id: "deepseek-chat" },
			{ ...flashModel, api: "anthropic-messages" },
		]) {
			completeSimpleMock.mockClear();
			await compact(
				preparation,
				wrongModel,
				undefined,
				undefined,
				undefined,
				undefined,
				undefined,
				undefined,
				undefined,
				undefined,
				undefined,
				"flash-session",
			);
			expect(completeSimpleMock.mock.calls[0][2].disableContinuation).toBeUndefined();
			expect(completeSimpleMock.mock.calls[0][2].toolChoice).toBeUndefined();
			expect(completeSimpleMock.mock.calls[0][2].cacheRetention).toBe("none");
		}
		completeSimpleMock.mockClear();
		await compact(preparation, flashModel, undefined);
		expect(JSON.stringify(completeSimpleMock.mock.calls[0][1].messages)).not.toContain("STOP at the end of the last");
		expect(completeSimpleMock.mock.calls[0][2].cacheRetention).toBe("none");

		completeSimpleMock.mockClear();
		await generateSummary(
			messages,
			flashModel,
			undefined,
			"test-key",
			undefined,
			undefined,
			undefined,
			"old checkpoint",
		);
		expect(instructionAtCall()).toContain("PRESERVE all existing information");
		expect(completeSimpleMock.mock.calls[0][2].cacheRetention).toBe("none");
	});

	it("rejects blank, length-limited, and tool-calling Flash summaries without saving", async () => {
		completeSimpleMock.mockResolvedValueOnce({ ...mockSummaryResponse, content: [{ type: "text", text: " \n" }] });
		await expect(replayFlash(flashPreparation())).rejects.toThrow("empty checkpoint");

		completeSimpleMock.mockResolvedValueOnce({
			...mockSummaryResponse,
			stopReason: "length",
			content: [{ type: "text", text: "partial" }],
		});
		await expect(replayFlash(flashPreparation())).rejects.toThrow("generation hit the token cap");

		completeSimpleMock.mockResolvedValueOnce(mockToolCallResponse);
		await expect(replayFlash(flashPreparation())).rejects.toThrow("attempted to call a tool");
	});
});
