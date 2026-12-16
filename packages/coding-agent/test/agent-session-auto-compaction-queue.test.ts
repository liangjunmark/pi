import { existsSync, mkdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Agent } from "@earendil-works/pi-agent-core";
import {
	type AssistantMessage,
	createAssistantMessageEventStream,
	fauxAssistantMessage,
	type Model,
} from "@earendil-works/pi-ai";
import { getModel, streamSimple } from "@earendil-works/pi-ai/compat";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AgentSession } from "../src/core/agent-session.ts";
import { AuthStorage } from "../src/core/auth-storage.ts";
import { type CompactionPreparation, prepareCompaction } from "../src/core/compaction/index.ts";
import { createAgentSession } from "../src/core/sdk.ts";
import { SessionManager } from "../src/core/session-manager.ts";
import { SettingsManager } from "../src/core/settings-manager.ts";
import { createModelRegistry, getModelRuntime } from "./model-runtime-test-utils.ts";
import { createTestResourceLoader } from "./utilities.ts";

describe("AgentSession auto-compaction queue resume", () => {
	let session: AgentSession;
	let sessionManager: SessionManager;
	let settingsManager: SettingsManager;
	let tempDir: string;

	beforeEach(async () => {
		tempDir = join(tmpdir(), `pi-auto-compaction-queue-${Date.now()}`);
		mkdirSync(tempDir, { recursive: true });

		const model = getModel("anthropic", "claude-sonnet-4-6")!;
		const agent = new Agent({
			streamFn: streamSimple,
			initialState: {
				model,
				systemPrompt: "Test",
				tools: [],
			},
		});

		sessionManager = SessionManager.inMemory();
		settingsManager = SettingsManager.create(tempDir, tempDir);
		const authStorage = AuthStorage.create(join(tempDir, "auth.json"));
		await authStorage.modify("anthropic", async () => ({ type: "api_key", key: "test-key" }));
		const modelRegistry = await createModelRegistry(authStorage, tempDir);

		session = new AgentSession({
			agent,
			sessionManager,
			settingsManager,
			cwd: tempDir,
			modelRuntime: getModelRuntime(modelRegistry),
			resourceLoader: createTestResourceLoader(),
		});
	});

	afterEach(() => {
		session.dispose();
		vi.restoreAllMocks();
		if (tempDir && existsSync(tempDir)) {
			rmSync(tempDir, { recursive: true });
		}
	});

	it("shares the agent's routing and payload transformation for GPT compaction", async () => {
		settingsManager.applyOverrides({ compaction: { keepRecentTokens: 1 } });
		const agent = session.agent;
		agent.state.model = { ...session.model!, id: "gpt-test" };
		agent.sessionId = "normal-request-route";
		agent.onPayload = () => ({ prompt_cache_key: "transformed" });
		sessionManager.appendMessage({ role: "user", content: "Earlier task", timestamp: 1 });
		sessionManager.appendMessage(fauxAssistantMessage("Earlier response"));
		sessionManager.appendMessage({ role: "user", content: "Keep this task", timestamp: 2 });
		agent.state.messages = sessionManager.buildSessionContext().messages;
		const requests = vi.fn();
		agent.streamFunction = async (model, context, options) => {
			requests(options?.sessionId, await options?.onPayload?.(context, model), options?.cacheRetention);
			const stream = createAssistantMessageEventStream();
			stream.push({ type: "done", reason: "stop", message: fauxAssistantMessage("checkpoint") });
			return stream;
		};
		await session.compact();
		expect(requests).toHaveBeenCalledExactlyOnceWith(
			"normal-request-route",
			{ prompt_cache_key: "transformed" },
			undefined,
		);
	});

	it("locates a Flash boundary through the SDK's cloned context and shares request routing", async () => {
		settingsManager.applyOverrides({ compaction: { keepRecentTokens: 1 } });
		const modelRuntime = session.modelRuntime;
		const model = {
			...session.model!,
			provider: "cc-switch-deep-seek",
			id: "deepseek-flash",
			api: "openai-responses",
			reasoning: true,
		};
		session.dispose();
		({ session } = await createAgentSession({
			cwd: tempDir,
			agentDir: tempDir,
			model,
			modelRuntime,
			sessionManager,
			settingsManager,
			resourceLoader: createTestResourceLoader(),
		}));
		const agent = session.agent;
		const transform = agent.transformContext!;
		const transformed = vi.fn(transform);
		agent.transformContext = transformed;
		agent.sessionId = "normal-request-route";
		agent.onPayload = () => ({ prompt_cache_key: "transformed" });
		sessionManager.appendMessage({ role: "user", content: "Earlier task", timestamp: 1 });
		sessionManager.appendMessage(fauxAssistantMessage("Earlier response with enough detail for the locator marker."));
		sessionManager.appendMessage({ role: "user", content: "Keep this task", timestamp: 2 });
		agent.state.messages = sessionManager.buildSessionContext().messages;
		const requests = vi.fn();
		let instruction = "";
		agent.streamFunction = async (model, context, options) => {
			const last = context.messages.at(-1);
			if (Array.isArray(last?.content)) {
				instruction = last.content
					.filter((block) => block.type === "text")
					.map((block) => block.text)
					.join("");
			}
			requests(options?.sessionId, await options?.onPayload?.(context, model), options?.cacheRetention, options);
			const stream = createAssistantMessageEventStream();
			stream.push({ type: "done", reason: "stop", message: fauxAssistantMessage("checkpoint") });
			return stream;
		};
		await session.compact();
		expect(transformed).toHaveBeenCalledTimes(1);
		const original = transformed.mock.calls[0][0];
		const converted = await transformed.mock.results[0].value;
		expect(converted).toEqual(original);
		expect(converted.at(-2)).not.toBe(original.at(-2));
		expect(converted.at(-1)).not.toBe(original.at(-1));
		expect(requests).toHaveBeenCalledTimes(1);
		const [sessionId, payload, cacheRetention, options] = requests.mock.calls[0];
		expect(sessionId).toBe("normal-request-route");
		expect(payload).toEqual({ prompt_cache_key: "transformed" });
		expect(cacheRetention).toBeUndefined();
		expect(options.disableContinuation).toBe(true);
		expect(options).not.toHaveProperty("toolChoice");
		expect(instruction).toContain("Do not call tools.");
		expect(instruction).toContain("STOP at the end of the last assistant message ending with");
	});

	it("uses Flash replay for automatic threshold compaction", async () => {
		settingsManager.applyOverrides({ compaction: { keepRecentTokens: 1 } });
		const agent = session.agent;
		agent.state.model = {
			...session.model!,
			provider: "cc-switch-deep-seek",
			id: "deepseek-flash",
			api: "openai-responses",
			reasoning: true,
		};
		agent.sessionId = "auto-flash-route";
		sessionManager.appendMessage({ role: "user", content: "Earlier task", timestamp: 1 });
		sessionManager.appendMessage(fauxAssistantMessage("Earlier response with enough detail for the locator marker."));
		sessionManager.appendMessage({ role: "user", content: "Keep this task", timestamp: 2 });
		agent.state.messages = sessionManager.buildSessionContext().messages;
		const capturedOptions: Record<string, unknown>[] = [];
		let instruction = "";
		agent.streamFunction = async (_model, context, options) => {
			capturedOptions.push(options as Record<string, unknown>);
			const last = context.messages.at(-1);
			if (Array.isArray(last?.content)) {
				instruction = last.content
					.filter((block) => block.type === "text")
					.map((block) => block.text)
					.join("");
			}
			const stream = createAssistantMessageEventStream();
			void Promise.resolve().then(() => {
				stream.push({ type: "done", reason: "stop", message: fauxAssistantMessage("checkpoint") });
			});
			return stream;
		};
		vi.spyOn(session.agent, "continue").mockResolvedValue();
		session.agent.followUp({
			role: "custom",
			customType: "test",
			content: [{ type: "text", text: "Queued custom" }],
			display: false,
			timestamp: Date.now(),
		});
		const runAutoCompaction = (
			session as unknown as {
				_runAutoCompaction: (reason: "overflow" | "threshold", willRetry: boolean) => Promise<boolean>;
			}
		)._runAutoCompaction.bind(session);
		await expect(runAutoCompaction("threshold", false)).resolves.toBe(true);
		expect(capturedOptions.at(-1)).toMatchObject({
			sessionId: "auto-flash-route",
			disableContinuation: true,
		});
		expect(capturedOptions.at(-1)).not.toHaveProperty("toolChoice");
		expect(instruction).toContain("Do not call tools.");
		expect(instruction).toContain("STOP at the end of the last assistant message ending with");
	});

	it("does not replay Flash on overflow or for a different model", async () => {
		settingsManager.applyOverrides({ compaction: { keepRecentTokens: 1 } });
		const agent = session.agent;
		const flashModel = {
			...session.model!,
			provider: "cc-switch-deep-seek",
			id: "deepseek-flash",
			api: "openai-responses",
			reasoning: true,
		};
		agent.state.model = flashModel;
		agent.sessionId = "auto-flash-route";
		sessionManager.appendMessage({ role: "user", content: "Earlier task", timestamp: 1 });
		sessionManager.appendMessage(fauxAssistantMessage("Earlier response with enough detail for the locator marker."));
		sessionManager.appendMessage({ role: "user", content: "Keep this task", timestamp: 2 });
		agent.state.messages = sessionManager.buildSessionContext().messages;
		const preparation = prepareCompaction(
			sessionManager.getBranch(),
			settingsManager.getCompactionSettings(flashModel),
		);
		if (!preparation) throw new Error("Expected preparation");
		const capturedOptions: Record<string, unknown>[] = [];
		agent.streamFunction = async (_model, _context, options) => {
			capturedOptions.push(options as Record<string, unknown>);
			const stream = createAssistantMessageEventStream();
			void Promise.resolve().then(() => {
				stream.push({ type: "done", reason: "stop", message: fauxAssistantMessage("checkpoint") });
			});
			return stream;
		};
		const runDefaultCompaction = (
			session as unknown as {
				_runDefaultCompaction: (
					preparation: CompactionPreparation,
					model: Model<any>,
					customInstructions: string | undefined,
					signal: AbortSignal,
					reason: "manual" | "threshold" | "overflow",
				) => Promise<unknown>;
			}
		)._runDefaultCompaction.bind(session);
		await runDefaultCompaction(preparation, flashModel, undefined, new AbortController().signal, "overflow");
		let options = capturedOptions.at(-1);
		expect(options?.cacheRetention).toBe("none");
		expect(options?.disableContinuation).toBeUndefined();
		expect(options?.toolChoice).toBeUndefined();
		expect(options?.sessionId).not.toBe("auto-flash-route");

		capturedOptions.length = 0;
		const gptModel = { ...flashModel, provider: "unmatched-provider", id: "gpt-test", api: "openai-responses" };
		await runDefaultCompaction(preparation, gptModel, undefined, new AbortController().signal, "manual");
		options = capturedOptions.at(-1);
		expect(options?.cacheRetention).toBe("none");
		expect(options?.disableContinuation).toBeUndefined();
		expect(options?.toolChoice).toBeUndefined();
		expect(options?.sessionId).not.toBe("auto-flash-route");
	});

	it("should resume after threshold compaction when only agent-level queued messages exist", async () => {
		settingsManager.applyOverrides({ compaction: { keepRecentTokens: 1 } });
		const model = session.model!;
		const now = Date.now();
		sessionManager.appendMessage({
			role: "user",
			content: [{ type: "text", text: "message to compact" }],
			timestamp: now - 1000,
		});
		sessionManager.appendMessage({
			role: "assistant",
			content: [{ type: "text", text: "assistant response to compact" }],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage: {
				input: 100,
				output: 0,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 100,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "stop",
			timestamp: now - 500,
		});
		session.agent.state.messages = sessionManager.buildSessionContext().messages;
		session.agent.streamFunction = (summaryModel) => {
			const stream = createAssistantMessageEventStream();
			void Promise.resolve().then(() => {
				stream.push({
					type: "done",
					reason: "stop",
					message: {
						...fauxAssistantMessage(
							"## Original Request\nMessage to compact\n## Progress So Far\nPending\n## Context Needed to Continue\nSee retained response.",
						),
						api: summaryModel.api,
						provider: summaryModel.provider,
						model: summaryModel.id,
						usage: {
							input: 10,
							output: 0,
							cacheRead: 0,
							cacheWrite: 0,
							totalTokens: 10,
							cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
						},
					},
				});
			});
			return stream;
		};

		session.agent.followUp({
			role: "custom",
			customType: "test",
			content: [{ type: "text", text: "Queued custom" }],
			display: false,
			timestamp: Date.now(),
		});

		expect(session.pendingMessageCount).toBe(0);
		expect(session.agent.hasQueuedMessages()).toBe(true);

		const continueSpy = vi.spyOn(session.agent, "continue").mockResolvedValue();

		const runAutoCompaction = (
			session as unknown as {
				_runAutoCompaction: (reason: "overflow" | "threshold", willRetry: boolean) => Promise<boolean>;
			}
		)._runAutoCompaction.bind(session);

		await expect(runAutoCompaction("threshold", false)).resolves.toBe(true);

		expect(continueSpy).not.toHaveBeenCalled();
	});

	it("should not compact repeatedly after overflow recovery already attempted", async () => {
		const model = session.model!;
		const overflowMessage: AssistantMessage = {
			role: "assistant",
			content: [{ type: "text", text: "" }],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage: {
				input: 0,
				output: 0,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 0,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "error",
			errorMessage: "prompt is too long",
			timestamp: Date.now(),
		};

		const runAutoCompactionSpy = vi
			.spyOn(
				session as unknown as {
					_runAutoCompaction: (reason: "overflow" | "threshold", willRetry: boolean) => Promise<void>;
				},
				"_runAutoCompaction",
			)
			.mockResolvedValue();

		const events: Array<{ type: string; reason: string; errorMessage?: string }> = [];
		session.subscribe((event) => {
			if (event.type === "compaction_end") {
				events.push({ type: event.type, reason: event.reason, errorMessage: event.errorMessage });
			}
		});

		const checkCompaction = (
			session as unknown as {
				_checkCompaction: (assistantMessage: AssistantMessage, skipAbortedCheck?: boolean) => Promise<void>;
			}
		)._checkCompaction.bind(session);

		await checkCompaction(overflowMessage);
		await checkCompaction({ ...overflowMessage, timestamp: Date.now() + 1 });

		expect(runAutoCompactionSpy).toHaveBeenCalledTimes(1);
		expect(events).toContainEqual({
			type: "compaction_end",
			reason: "overflow",
			errorMessage:
				"Context overflow recovery failed after one compact-and-retry attempt. Try reducing context or switching to a larger-context model.",
		});
	});

	it("should ignore stale pre-compaction assistant usage on pre-prompt compaction checks", async () => {
		const model = session.model!;
		const staleAssistantTimestamp = Date.now() - 10_000;
		const staleAssistant: AssistantMessage = {
			role: "assistant",
			content: [{ type: "text", text: "large response before compaction" }],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage: {
				input: 600_000,
				output: 10_000,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 610_000,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "stop",
			timestamp: staleAssistantTimestamp,
		};

		sessionManager.appendMessage({
			role: "user",
			content: [{ type: "text", text: "before compaction" }],
			timestamp: staleAssistantTimestamp - 1000,
		});
		sessionManager.appendMessage(staleAssistant);

		const firstKeptEntryId = sessionManager.getEntries()[0]!.id;
		sessionManager.appendCompaction("summary", firstKeptEntryId, staleAssistant.usage.totalTokens, undefined, false);

		sessionManager.appendMessage({
			role: "user",
			content: [{ type: "text", text: "session recovery payload" }],
			timestamp: Date.now(),
		});

		const runAutoCompactionSpy = vi
			.spyOn(
				session as unknown as {
					_runAutoCompaction: (reason: "overflow" | "threshold", willRetry: boolean) => Promise<void>;
				},
				"_runAutoCompaction",
			)
			.mockResolvedValue();

		const checkCompaction = (
			session as unknown as {
				_checkCompaction: (assistantMessage: AssistantMessage, skipAbortedCheck?: boolean) => Promise<void>;
			}
		)._checkCompaction.bind(session);

		await checkCompaction(staleAssistant, false);

		expect(runAutoCompactionSpy).not.toHaveBeenCalled();
	});

	it("should trigger threshold compaction for error messages using last successful usage", async () => {
		const model = session.model!;

		// A successful assistant message with token usage just over the compaction threshold.
		// Compute this from the selected model so generated catalog context-window changes do not break the test.
		const compactionSettings = settingsManager.getCompactionSettings();
		const thresholdTokens = (model.contextWindow ?? 200_000) - compactionSettings.reserveTokens + 1;
		const successfulAssistant: AssistantMessage = {
			role: "assistant",
			content: [{ type: "text", text: "large successful response" }],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage: {
				input: thresholdTokens - 10_000,
				output: 10_000,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: thresholdTokens,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "stop",
			timestamp: Date.now(),
		};

		// An error message (e.g. 529 overloaded) with no useful usage data
		const errorAssistant: AssistantMessage = {
			role: "assistant",
			content: [{ type: "text", text: "" }],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage: {
				input: 0,
				output: 0,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 0,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "error",
			errorMessage: "529 overloaded",
			timestamp: Date.now() + 1000,
		};

		// Put both messages into agent state so estimateContextTokens can find the successful one
		session.agent.state.messages = [
			{ role: "user", content: [{ type: "text", text: "hello" }], timestamp: Date.now() - 1000 },
			successfulAssistant,
			{ role: "user", content: [{ type: "text", text: "another prompt" }], timestamp: Date.now() + 500 },
			errorAssistant,
		];

		const runAutoCompactionSpy = vi
			.spyOn(
				session as unknown as {
					_runAutoCompaction: (reason: "overflow" | "threshold", willRetry: boolean) => Promise<void>;
				},
				"_runAutoCompaction",
			)
			.mockResolvedValue();

		const checkCompaction = (
			session as unknown as {
				_checkCompaction: (assistantMessage: AssistantMessage, skipAbortedCheck?: boolean) => Promise<void>;
			}
		)._checkCompaction.bind(session);

		await checkCompaction(errorAssistant);

		expect(runAutoCompactionSpy).toHaveBeenCalledWith("threshold", false);
	});

	it("should not trigger threshold compaction for error messages when no prior usage exists", async () => {
		const model = session.model!;

		// An error message with no prior successful assistant in context
		const errorAssistant: AssistantMessage = {
			role: "assistant",
			content: [{ type: "text", text: "" }],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage: {
				input: 0,
				output: 0,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 0,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "error",
			errorMessage: "529 overloaded",
			timestamp: Date.now(),
		};

		session.agent.state.messages = [
			{ role: "user", content: [{ type: "text", text: "hello" }], timestamp: Date.now() - 1000 },
			errorAssistant,
		];

		const runAutoCompactionSpy = vi
			.spyOn(
				session as unknown as {
					_runAutoCompaction: (reason: "overflow" | "threshold", willRetry: boolean) => Promise<void>;
				},
				"_runAutoCompaction",
			)
			.mockResolvedValue();

		const checkCompaction = (
			session as unknown as {
				_checkCompaction: (assistantMessage: AssistantMessage, skipAbortedCheck?: boolean) => Promise<void>;
			}
		)._checkCompaction.bind(session);

		await checkCompaction(errorAssistant);

		expect(runAutoCompactionSpy).not.toHaveBeenCalled();
	});

	it("should not trigger threshold compaction for error messages when only kept pre-compaction usage exists", async () => {
		const model = session.model!;
		const preCompactionTimestamp = Date.now() - 10_000;

		// A "kept" assistant message from before compaction with high usage
		const keptAssistant: AssistantMessage = {
			role: "assistant",
			content: [{ type: "text", text: "kept response from before compaction" }],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage: {
				input: 180_000,
				output: 10_000,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 190_000,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "stop",
			timestamp: preCompactionTimestamp,
		};

		// Record the kept assistant in the session and create a compaction after it
		sessionManager.appendMessage({
			role: "user",
			content: [{ type: "text", text: "before compaction" }],
			timestamp: preCompactionTimestamp - 1000,
		});
		sessionManager.appendMessage(keptAssistant);
		const firstKeptEntryId = sessionManager.getEntries()[0]!.id;
		sessionManager.appendCompaction("summary", firstKeptEntryId, keptAssistant.usage.totalTokens, undefined, false);

		// Post-compaction error message
		const errorAssistant: AssistantMessage = {
			role: "assistant",
			content: [{ type: "text", text: "" }],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage: {
				input: 0,
				output: 0,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 0,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "error",
			errorMessage: "529 overloaded",
			timestamp: Date.now(),
		};

		// Agent state has the kept assistant (pre-compaction) and the error (post-compaction)
		session.agent.state.messages = [
			{ role: "user", content: [{ type: "text", text: "kept user msg" }], timestamp: preCompactionTimestamp - 1000 },
			keptAssistant,
			{ role: "user", content: [{ type: "text", text: "new prompt" }], timestamp: Date.now() - 500 },
			errorAssistant,
		];

		const runAutoCompactionSpy = vi
			.spyOn(
				session as unknown as {
					_runAutoCompaction: (reason: "overflow" | "threshold", willRetry: boolean) => Promise<void>;
				},
				"_runAutoCompaction",
			)
			.mockResolvedValue();

		const checkCompaction = (
			session as unknown as {
				_checkCompaction: (assistantMessage: AssistantMessage, skipAbortedCheck?: boolean) => Promise<void>;
			}
		)._checkCompaction.bind(session);

		await checkCompaction(errorAssistant);

		// Should NOT compact because the only usage data is from a kept pre-compaction message
		expect(runAutoCompactionSpy).not.toHaveBeenCalled();
	});
});
