// fcitx5 input method: type romanized Khmer, get Khmer script candidates (phrase mode).
//
// Letters, digits (kmeng2 -> ក្មេងៗ), spaces and . : (-> ។ ៖) build the phrase; Enter or a click commits the highlighted
// candidate; Up/Down/Tab move; Backspace edits; Escape cancels. Any other key commits the top candidate first.
#include "samdei_decoder.h"

#include <fcitx-utils/key.h>
#include <fcitx-utils/log.h>
#include <fcitx/addonfactory.h>
#include <fcitx/addoninstance.h>
#include <fcitx/addonmanager.h>
#include <fcitx/candidatelist.h>
#include <fcitx/inputcontext.h>
#include <fcitx/inputcontextmanager.h>
#include <fcitx/inputcontextproperty.h>
#include <fcitx/inputmethodengine.h>
#include <fcitx/inputpanel.h>
#include <fcitx/instance.h>

#include <memory>
#include <string>

#ifndef KHMER_MODEL_DIR
#define KHMER_MODEL_DIR "/usr/share/khmer-roman-ime/model"
#endif

namespace {

struct KhmerState : fcitx::InputContextProperty {
    std::string typed; // the Latin text of the phrase being composed
};

class KhmerEngine;

class KhmerCandidate : public fcitx::CandidateWord {
public:
    KhmerCandidate(KhmerEngine *engine, std::string text) : fcitx::CandidateWord(fcitx::Text(text)), engine_(engine), text_(std::move(text)) {}
    void select(fcitx::InputContext *ic) const override;

private:
    KhmerEngine *engine_;
    std::string text_;
};

class KhmerEngine : public fcitx::InputMethodEngineV2 {
public:
    explicit KhmerEngine(fcitx::Instance *instance) : instance_(instance) {
        instance_->inputContextManager().registerProperty("khmerRomanState", &factory_);
        try {
            decoder_ = std::make_unique<khmer::SamdeiDecoder>(KHMER_MODEL_DIR);
        } catch (const std::exception &e) {
            FCITX_ERROR() << "khmer-roman: cannot load the model from " KHMER_MODEL_DIR ": " << e.what();
        }
    }

    void keyEvent(const fcitx::InputMethodEntry &, fcitx::KeyEvent &event) override {
        if (event.isRelease() || !decoder_) return;
        auto *ic = event.inputContext();
        auto &typed = state(ic).typed;
        const auto key = event.key();
        const auto sym = key.sym();
        const bool plain = !key.states().testAny(fcitx::KeyStates{fcitx::KeyState::Ctrl, fcitx::KeyState::Alt,
                                                                   fcitx::KeyState::Super});
        const bool letter = (sym >= FcitxKey_a && sym <= FcitxKey_z) || (sym >= FcitxKey_A && sym <= FcitxKey_Z);
        const bool digit = sym >= FcitxKey_0 && sym <= FcitxKey_9;

        const bool extender = sym == FcitxKey_space || sym == FcitxKey_period || sym == FcitxKey_colon;

        // A phrase starts at a letter or digit (123 -> 123 / ១២៣); spaces and . : only extend one
        // (the model turns . : into ។ ៖).
        if (plain && (letter || digit || (!typed.empty() && extender))) {
            typed += static_cast<char>(sym);
            update(ic);
            return event.filterAndAccept();
        }
        if (typed.empty()) return;

        auto *list = ic->inputPanel().candidateList().get();
        auto *cursor = list ? list->toCursorMovable() : nullptr;
        if (key.check(FcitxKey_BackSpace)) {
            typed.pop_back();
            update(ic);
        } else if (key.check(FcitxKey_Escape)) {
            clear(ic);
        } else if (key.check(FcitxKey_Return) || key.check(FcitxKey_KP_Enter)) {
            commitCursor(ic);
        } else if (cursor && (key.check(FcitxKey_Down) || key.check(FcitxKey_Tab))) {
            cursor->nextCandidate();
            ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
        } else if (cursor && (key.check(FcitxKey_Up) || key.check(FcitxKey_ISO_Left_Tab) ||
                              key.check(FcitxKey_Tab, fcitx::KeyState::Shift))) {
            cursor->prevCandidate();
            ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
        } else if (key.isModifier()) {
            // Shift alone (for capitals) must not end the phrase.
        } else {
            commitCursor(ic); // punctuation, arrows, shortcuts...: keep the phrase, then let the key through
            return;
        }
        event.filterAndAccept();
    }

    void reset(const fcitx::InputMethodEntry &, fcitx::InputContextEvent &event) override { clear(event.inputContext()); }

    void deactivate(const fcitx::InputMethodEntry &, fcitx::InputContextEvent &event) override {
        // Switching away must not lose what was typed: keep it as the Latin text.
        auto *ic = event.inputContext();
        if (!state(ic).typed.empty()) commit(ic, state(ic).typed);
    }

    void commit(fcitx::InputContext *ic, const std::string &text) {
        ic->commitString(text);
        clear(ic);
    }

private:
    KhmerState &state(fcitx::InputContext *ic) { return *ic->propertyFor(&factory_); }

    void commitCursor(fcitx::InputContext *ic) {
        auto list = ic->inputPanel().candidateList();
        if (list && list->size() > 0) {
            list->candidate(std::max(0, list->cursorIndex())).select(ic);
        } else {
            commit(ic, state(ic).typed);
        }
    }

    void clear(fcitx::InputContext *ic) {
        state(ic).typed.clear();
        ic->inputPanel().reset();
        ic->updatePreedit();
        ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
    }

    // ponytail: converts synchronously on every key (3-6 ms for a short phrase); move to a worker thread if long
    // phrases ever feel laggy.
    void update(fcitx::InputContext *ic) {
        const auto &typed = state(ic).typed;
        if (typed.empty()) return clear(ic);
        auto &panel = ic->inputPanel();
        panel.reset();

        fcitx::Text preedit(typed, fcitx::TextFormatFlag::Underline);
        preedit.setCursor(static_cast<int>(typed.size()));
        if (ic->capabilityFlags().test(fcitx::CapabilityFlag::Preedit)) {
            panel.setClientPreedit(preedit);
        } else {
            panel.setPreedit(preedit);
        }

        std::vector<std::string> texts;
        try {
            texts = khmer::convert(*decoder_, typed);
        } catch (const std::exception &e) {
            FCITX_ERROR() << "khmer-roman: conversion failed: " << e.what();
            texts = {typed};
        }
        auto list = std::make_unique<fcitx::CommonCandidateList>();
        list->setPageSize(static_cast<int>(texts.size()));
        list->setLabels(std::vector<std::string>(texts.size(), "")); // digits are input (ៗ), not selection keys
        list->setCursorIncludeUnselected(false);
        for (auto &t : texts) list->append<KhmerCandidate>(this, t);
        list->setGlobalCursorIndex(0);
        panel.setCandidateList(std::move(list));

        ic->updatePreedit();
        ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
    }

    fcitx::Instance *instance_;
    fcitx::FactoryFor<KhmerState> factory_{[](fcitx::InputContext &) { return new KhmerState; }};
    std::unique_ptr<khmer::SamdeiDecoder> decoder_;
};

void KhmerCandidate::select(fcitx::InputContext *ic) const { engine_->commit(ic, text_); }

class KhmerEngineFactory : public fcitx::AddonFactory {
    fcitx::AddonInstance *create(fcitx::AddonManager *manager) override { return new KhmerEngine(manager->instance()); }
};

} // namespace

FCITX_ADDON_FACTORY(KhmerEngineFactory);
