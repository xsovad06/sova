// The Agents page modules' import path for the shared click dispatcher, which lives in components/actions.js so
// no page depends on another page's folder. One module instance: this re-exports it, it does not copy it.

export { actionAttrs, init, registerActions } from '../../components/actions.js';
