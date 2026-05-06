# config.py is a separate Python file where you store configuration
# settings for your Flask app. Think of it like a control panel for the
# application: it holds values that control how the app behaves, not the
# main logic itself.
#
# Simple examples:
#   DEBUG = True       -> show errors and detailed output during development
#   SECRET_KEY = 'abc123' -> secret value used for session signing/security
#
# In this app, Config defines common settings, and DevelopmentConfig
# enables DEBUG mode for local development.

class Config(object):

    SECRET_KEY = 'shayyan'

    SESSION_COOKIE_SECURE = True
    DEFAULT_THEME = None

class DevelopmentConfig(Config):
    DEBUG = True